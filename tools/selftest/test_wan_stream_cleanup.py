import gc
import importlib.util
import queue
import unittest
import weakref
from pathlib import Path
from unittest.mock import Mock

class StreamingCleanupTests(unittest.TestCase):
    def test_close_releases_cpu_weight_references(self):
        spec = importlib.util.spec_from_file_location("wan_stream_cleanup", Path("tools/wan_stream.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        class Weight: pass
        class Layout:
            def __init__(self, value): self.cpu = [value]
            def bind(self, value): pass
        weight = Weight()
        ref = weakref.ref(weight)
        obj = object.__new__(module.BlockStreamer)
        obj.handles = []
        obj.q = queue.Queue()
        obj.loader = Mock()
        obj.loader.is_alive.return_value = False
        obj.torch = Mock()
        obj.layouts = [Layout(weight)]
        obj.arenas, obj.staging, obj.blocks = [], [], []
        obj.res_arenas, obj.pending = {}, {}
        del weight
        obj.close()
        gc.collect()
        self.assertIsNone(ref())

    def test_live_loader_preserves_buffers(self):
        spec = importlib.util.spec_from_file_location("wan_stream_cleanup2", Path("tools/wan_stream.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        obj = object.__new__(module.BlockStreamer)
        obj.handles = []
        obj.q = queue.Queue()
        obj.loader = Mock()
        obj.loader.is_alive.return_value = True
        obj.layouts = [object()]
        with self.assertRaises(RuntimeError):
            obj.close()
        self.assertEqual(len(obj.layouts), 1)

if __name__ == "__main__":
    unittest.main()
