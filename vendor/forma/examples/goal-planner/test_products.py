"""Black-box tests against the real stdio gateway and native release binaries."""
import hashlib
from itertools import combinations
import json
import re
import shutil
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rigid-stack"))
from stack import Client


BOX = {"engine": "forma", "code": "part = box(1,2,0.5)", "output": "shape.glb"}
CAMERA = ('\ncamera(fov=36) | frame(fill=0.62,az=32,el=25)\nenv("studio_3point")'
          '\nrender(engine="fast",res=(128,128),tone="agx")')
STILL = {"engine": "jolteon", "code": 'import("${mesh}")' + CAMERA, "output": "still.png"}
TREE = {"engine": "bonedry", "code": 'rig = tree_rig("oak", res=12)\n'
        'clip = rig | animate(name="wind",duration=1,fps=4) | wind_sway(speed=5.5)',
        "output": "tree.glb"}


class NativeGoals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = Client([sys.executable, str(HERE / "gateway.py"), "--output", tmp.name], self.root)
        self.addCleanup(self.client.close)

    def achieve(self, **args):
        return json.loads(self.client.call("achieve", **args))

    def artifact(self, response, goal, slot="file"):
        entry = response["products"][goal]
        path = Path(entry["files"][slot])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"][slot])
        return path

    def test_shared_producer_satisfies_both_goal_orders(self):
        products = {
            "mesh": [dict(BOX, kind="conditioned"), dict(BOX, kind="cad", code="ball=sphere(1)")],
            "derived": dict(BOX, code='part=load("${mesh}")', requires={"mesh": "cad"}),
        }
        for goals in (["mesh", "derived"], ["derived", "mesh"]):
            result = self.achieve(goals=goals, products=products, refresh=True)
            self.assertEqual(result["ran"], ["mesh", "derived"])
            self.assertIn(b'"name":"ball"', self.artifact(result, "mesh").read_bytes())

    def test_all_nonempty_engine_subsets(self):
        seed = self.artifact(self.achieve(goals=["seed"], products={"seed": BOX}), "seed")
        definitions = {"forma": BOX, "bonedry": TREE,
                       "hullyeah": {"engine": "hullyeah", "code": 'asset = load("${original}") | fix_normals()',
                                    "output": "fixed.glb"},
                       "jolteon": {"engine": "jolteon", "code": 'part = box(1,2,0.5)' + CAMERA, "output": "still.png"}}
        for size in range(1, 5):
            for group in combinations(definitions, size):
                with self.subTest(group=group):
                    result = self.achieve(goals=list(group), products=definitions, inputs={"original": str(seed)}, refresh=True)
                    self.assertEqual(result["ran"], list(group))
                    for name in group:
                        magic = self.artifact(result, name).read_bytes()[:4]
                        self.assertEqual(magic, b"\x89PNG" if name == "jolteon" else b"glTF")

    def test_goal_selection_reuse_and_rollback(self):
        variants = [dict(STILL, code='import("${photo_source}")' + CAMERA), STILL]
        products = {"poster": variants, "mesh": BOX, "unused": TREE}
        plan = self.achieve(goals=["poster"], products=products, plan_only=True)
        self.assertEqual([(n["goal"], n["engine"]) for n in plan["plan"]], [("mesh", "forma"), ("poster", "jolteon")])
        self.assertEqual(plan["revision"], 0)
        built = self.achieve(goals=["poster"], products=products)
        self.assertEqual(built["ran"], ["mesh", "poster"])
        self.artifact(built, "poster")
        self.assertEqual(self.achieve(goals=["poster"])["ran"], [])
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.achieve(goals=["mesh"], products={"mesh": dict(BOX, code="${mesh}")})
        with self.assertRaisesRegex(ValueError, "nonempty file"):
            self.achieve(goals=["broken"], products={"broken": {"engine": "forma", "calls":
                         [{"tool": "inspect", "args": {"topic": "scene"}}], "output": "missing.glb"}})
        with self.assertRaisesRegex(ValueError, "PNG sizes"):
            self.achieve(goals=["bad_size"], products={"bad_size": dict(STILL, png_size=[64, 64])})
        self.assertEqual(self.achieve(goals=["poster"], revision=2)["products"], built["products"])
        changed = self.achieve(goals=["poster"], products={"mesh": dict(BOX, code="part = sphere(1)")})
        self.assertEqual(changed["ran"], ["mesh", "poster"])
        self.assertNotEqual(changed["products"]["poster"]["sha256"], built["products"]["poster"]["sha256"])

    def test_external_inputs_and_alternative_routes(self):
        shape = self.artifact(self.achieve(goals=["seed"], products={"seed": BOX}), "seed")
        source = self.root / "scan.glb"
        shutil.copyfile(shape, source)
        variants = [dict(STILL, code='import("${scan}")' + CAMERA), STILL]
        args = dict(goals=["poster"], products={"poster": variants, "mesh": BOX}, inputs={"scan": str(source)})
        first = self.achieve(**args)
        self.assertEqual(first["ran"], ["poster"])
        other = self.artifact(self.achieve(goals=["seed"], products={"seed": dict(BOX, code="ball = sphere(1)")}), "seed")
        shutil.copyfile(other, source)
        updated = self.achieve(goals=["poster"])
        self.assertEqual(updated["ran"], ["poster"])
        self.assertNotEqual(first["products"]["poster"]["sha256"], updated["products"]["poster"]["sha256"])
        source.unlink()
        self.assertEqual(self.achieve(goals=["poster"])["ran"], ["mesh", "poster"])

    def test_published_example_and_recipe_as_a_dependency(self):
        sample = re.search(r"```json\n(.*?)\n```", (HERE / "README.md").read_text(), re.S)
        self.artifact(self.achieve(**json.loads(sample[1])), "poster")
        recipe = HERE.parent / "rigid-stack"
        result = self.achieve(goals=["inspect_clip"], products={"inspect_clip": {
            "engine": "hullyeah", "calls": [
                {"tool": "eval", "args": {"code": 'asset = load("${animated}")'}}, {"tool": "inspect"}]}},
            geometry=(recipe / "hinge.forma").read_text(), motion=(recipe / "hinge.bd").read_text())
        self.assertEqual(result["verified"]["samples_matching_motion_per_link"], 25)
        self.assertTrue(result["products"]["inspect_clip"]["text"])

    def test_handoffs_native_tools_and_named_outputs(self):
        products = {
            "poster": dict(STILL, code='import("${clean}")' + CAMERA),
            "clean": {"engine": "hullyeah", "code": 'asset = load("${tree}") | fix_normals()', "output": "clean.glb"},
            "tree": TREE,
            "formats": dict(BOX, output={"mesh": "model.glb", "print": "print.stl"}),
            "inspection": {"engine": "hullyeah", "calls": [
                {"tool": "eval", "args": {"code": 'asset = load("${formats:mesh}")'}}, {"tool": "inspect"}]}}
        r = self.achieve(goals=["poster", "formats", "inspection"], products=products)
        self.assertEqual(r["ran"], ["tree", "clean", "poster", "formats", "inspection"])
        self.assertTrue(self.artifact(r, "poster").read_bytes().startswith(b"\x89PNG"))
        self.artifact(r, "formats", "print")
        self.assertTrue(r["products"]["inspection"]["text"])
        self.assertIn("eval", [t["name"] for t in self.achieve(catalog="hullyeah")["tools"]])


    def test_typed_alternatives_and_changed_receipt(self):
        result = self.achieve(goals=["poster", "mesh"], products={
            "mesh": [dict(BOX, kind="skinned"), dict(BOX, kind="cad")],
            "poster": dict(STILL, requires={"mesh": "cad"}),
        })
        mesh = result["products"]["mesh"]
        with self.assertRaisesRegex(ValueError, "requires kind"):
            self.achieve(goals=["poster"], products={"mesh": dict(BOX, kind="skinned")})
        updated = self.achieve(goals=["poster", "mesh"], receipt="changed",
                                products={"poster": dict(STILL, code=STILL["code"].replace("az=32", "az=78"),
                                                         requires={"mesh": "cad"})})
        self.assertEqual(updated["ran"], ["poster"])
        self.assertEqual(set(updated["products"]), {"poster"})
        self.assertEqual(self.achieve(goals=["poster", "mesh"])["products"]["mesh"], mesh)

    def test_scene_import_preserves_rig_parts_and_excludes_hulls(self):
        base = dict(BOX, code="base = box(1,0.8,0.2) | cut(cyl(0.09,1))\n"
                             "arm = box(0.31,0.2,0.11,at=(0.12,0,0.30))")
        handoff = self.achieve(catalog="planner")["handoff"]
        r = self.achieve(goals=["cad"], products={
            "solid": base,
            "baked": dict(handoff, code=handoff["code"] + " | uv_pack() | decompose(max_hulls=3,per_part=true)"),
            "cad": dict(BOX, code='load_scene("${baked}")'),
        })
        raw = self.artifact(r, "cad").read_bytes()
        size = int.from_bytes(raw[12:16], "little")
        nodes = json.loads(raw[20:20 + size])["nodes"]
        self.assertEqual({n["name"] for n in nodes if "mesh" in n}, {"base", "arm"})

    def test_explicit_solid_conversion(self):
        r = self.achieve(goals=["solid"], products={
            "tree": TREE,
            "solid": dict(BOX, code='tree = load_solid("${tree}")', output="static.glb"),
        })
        static = self.artifact(r, "solid")
        checked = self.achieve(goals=["check"], inputs={"static": str(static)},
                              products={"check": dict(BOX, code='part = load("${static}")')})
        self.artifact(checked, "check")


if __name__ == "__main__":
    unittest.main()
