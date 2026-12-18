"""Exercise the public gateway entry point against the native engines."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from stack import Client, HERE


class GatewayTest(unittest.TestCase):
    def connect(self, *mode):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        client = Client([sys.executable, str(HERE / "stack.py"), *mode,
                         "--output", str(root / "sessions")], root)
        self.addCleanup(client.close)
        return client

    def test_advertised_tools(self):
        for mode, expected in [((), ["achieve"]), (("sdk",), ["execute"]),
                               (("receipt",), ["run", "inspect"])]:
            with self.subTest(mode=mode):
                client = self.connect(*mode)
                tools = client.request("tools/list", {})["tools"]
                self.assertEqual([tool["name"] for tool in tools], expected)

    def test_recover_condition_then_reuse_verified_asset(self):
        client = self.connect()
        def achieve(**fields):
            return json.loads(client.call("achieve", goals=["preview"], **fields))

        with self.assertRaisesRegex(ValueError, "supply geometry"):
            achieve()
        built = achieve(geometry=(HERE / "hinge.forma").read_text(),
                        motion=(HERE / "hinge.bd").read_text(), frames=[0, 24],
                        preferred_condition="| weld(preserve_parts=true)")
        self.assertEqual(built["revision"], 1)
        self.assertEqual(len(built["repairs"]), 1)
        self.assertEqual(built["verified"]["maps_preserved"], 3)
        self.assertEqual(built["verified"]["samples_matching_motion_per_link"], 25)
        self.assertTrue(all(built["verified"]["attached_hulls"].values()))
        model = Path(built["directory"]) / built["files"]["animated"]
        original = model.read_bytes()

        with self.assertRaisesRegex(ValueError, "current revision is 1"):
            achieve(revision=0, azimuth=-40)
        with self.assertRaisesRegex(ValueError, "frame must be"):
            achieve(revision=1, frames=[0, 25])

        edited = achieve(revision=1, azimuth=-40)
        self.assertEqual(edited["revision"], 2)
        self.assertEqual(edited["ran"], ["preview", "preview"])
        self.assertEqual(edited["repairs"], [])
        self.assertEqual(edited["files"], built["files"])
        self.assertEqual(edited["verified"], built["verified"])
        self.assertEqual([(v["azimuth"], v["frame"]) for v in edited["previews"]],
                         [(-40, 0), (-40, 24)])
        self.assertEqual(model.read_bytes(), original)

    def test_scripted_workflow(self):
        client = self.connect("sdk")
        source = dict(geometry=(HERE / "hinge.forma").read_text(), motion=(HERE / "hinge.bd").read_text())
        first = json.loads(client.call("execute", **source, program="cad()\nvisual()\nanimated()"))
        second = json.loads(client.call("execute", revision=first["revision"],
                                        program="for f in [0,24]:\n    preview(32,f)"))
        self.assertEqual(second["files"]["animated"], first["files"]["animated"])
        self.assertEqual([p["frame"] for p in second["previews"]], [0, 24])


if __name__ == "__main__":
    unittest.main()
