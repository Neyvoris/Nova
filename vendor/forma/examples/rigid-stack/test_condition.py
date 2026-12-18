"""Native integration regressions for the gateway's conditioning override."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from stack import Client, CONDITION, HERE, validate_animated_asset
from rigid_glb import read_glb, write_glb


class ConditionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = temp.name
        self.root = Path(directory)
        self.client = Client([sys.executable, str(HERE/"stack.py"), "receipt", "--output", directory], self.root)
        self.addCleanup(self.client.close)
        self.source = {"geometry": (HERE/"hinge.forma").read_text(), "motion": (HERE/"hinge.bd").read_text()}

    def run_scene(self, **args):
        return json.loads(self.client.call("run", **args))

    def test_reject_then_retry_and_preserve_last_good_revision(self):
        with self.assertRaisesRegex(ValueError, "Omit condition"):
            self.run_scene(**self.source, condition="strict Jolteon")
        first = self.run_scene(**self.source)
        directory = Path(json.loads(self.client.call("inspect", stage="files"))["directory"])
        original = (directory/first["animated"]).read_bytes()
        for pipe, message in [
            ("| weld(preserve_parts=true) | fix_normals()", "collision hull"),
            ("| uv_pack() | bake_maps(res=64)", "collision hull"),
            ("| decompose(per_part=true,max_hulls=3)", "bake"),
        ]:
            with self.subTest(pipe=pipe), self.assertRaisesRegex(ValueError, message):
                self.run_scene(revision=1, condition=pipe)
            self.assertFalse((directory/"r2").exists())
            self.assertEqual((directory/first["animated"]).read_bytes(), original)
        self.assertEqual(self.run_scene(revision=1, azimuth=-40)["ran"], ["jolteon"])
        custom = self.run_scene(revision=2, condition=CONDITION.replace("res=128", "res=64"))
        self.assertEqual(custom["revision"], 3)
        doc, _ = read_glb(directory/custom["animated"])
        self.assertEqual(len(doc["images"]), 3)

    def test_check_bindings_and_hulls_on_the_published_mesh(self):
        self.run_scene(**self.source)
        files = json.loads(self.client.call("inspect", stage="files"))
        directory = Path(files["directory"])
        cad = directory / files["cad"]
        animated = directory / files["animated"]
        candidate = self.root / "candidate.glb"

        doc, binary = read_glb(animated)
        arm = next(node for node in doc["nodes"] if node["name"] == "arm")
        arm.pop("children")
        write_glb(candidate, doc, binary)
        with self.assertRaisesRegex(ValueError, "arm has no attached collision hull"):
            validate_animated_asset(cad, candidate)

        doc, binary = read_glb(animated)
        material = doc["materials"][0]
        material["pbrMetallicRoughness"].pop("baseColorTexture")
        write_glb(candidate, doc, binary)
        with self.assertRaisesRegex(ValueError, "missing embedded baseColorTexture"):
            validate_animated_asset(cad, candidate)

    def test_single_material_bake(self):
        result = self.run_scene(geometry='base = box(1,1,0.2)', motion='''
rig = assembly | rig_from_parts(root="asset",name="single")
clip = rig | animate(name="spin",duration=1,fps=4) | turntable()
''')
        self.assertEqual(result["revision"], 1)


if __name__ == "__main__":
    unittest.main()
