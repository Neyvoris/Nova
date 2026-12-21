"""V19.5 tests. CPU only by default; the last class needs CUDA and uses tiny tensors (< 100 MB)."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
import wan_attention  # noqa: E402
import wan_profiles  # noqa: E402
import wan_quality  # noqa: E402
import wan_video  # noqa: E402

BASE = ["--image", "x.png", "--prompt", "p"]


class Profiles(unittest.TestCase):
    def test_new_presets_are_dense_and_independent(self):
        for name, attention, fp8, factor in (("quality", "cudnn", False, 2), ("balanced", "hybrid", False, 2),
                                             ("fast", "sage", True, 4)):
            a = wan_video.parse([*BASE, "--speed-profile", "v19.5-" + name])
            self.assertEqual((a.temporal, a.attention, a.fp8_matmul, a.interpolate),
                             ("dense", attention, fp8, factor))
            self.assertEqual((a.image_fit, a.denoise_guard, a.save_native), ("aspect", "on", "on"))
        self.assertNotIn("v19.5-quality", wan_profiles.APPROXIMATE)

    def test_old_presets_keep_their_behaviour(self):
        for name in ("quality", "v19.1", "v19.1-exact", "v19.3-balanced", "v19.4-control", "v19.4-restore"):
            a = wan_video.parse([*BASE, "--speed-profile", name])
            self.assertEqual((a.image_fit, a.denoise_guard, a.save_native, a.video_crf, a.sigma_schedule),
                             ("legacy", "off", "off", None, "beta"), name)
        self.assertEqual(wan_video.parse([*BASE, "--speed-profile", "v19.3-balanced"]).temporal, "sparse")

    def test_explicit_flags_win(self):
        a = wan_video.parse([*BASE, "--speed-profile", "v19.5-quality", "--interpolate", "1", "--image-fit", "pad"])
        self.assertEqual((a.interpolate, a.image_fit), (1, "pad"))


class AttentionPolicy(unittest.TestCase):
    def test_index_list(self):
        self.assertEqual(wan_attention.parse_index_list("0, 2-4"), {0, 2, 3, 4})
        self.assertEqual(wan_attention.parse_index_list(""), frozenset())
        with self.assertRaises(ValueError):
            wan_attention.parse_index_list("4-2")

    def test_hybrid(self):
        a = wan_attention.Attention("hybrid", True, dense_layers={3}, dense_steps={1})
        self.assertFalse(a.use_int8())                       # no context: exact
        a.step = 2
        a.context("self", 5)
        self.assertTrue(a.use_int8())
        a.context("cross", 5)
        self.assertFalse(a.use_int8())
        a.context("self", 3)
        self.assertFalse(a.use_int8())
        a.step = 1
        a.context("self", 5)
        self.assertFalse(a.use_int8())

    def test_sage_keeps_v19_3_behaviour(self):
        a = wan_attention.Attention("sage", True)
        a.context("cross", 0)
        self.assertTrue(a.use_int8())


class Picture(unittest.TestCase):
    def test_aspect(self):
        self.assertEqual(wan_quality.aspect_size(512, 512, 960, 960), (960, 960))
        for sw, sh in ((1920, 1080), (1080, 1920), (1000, 1333), (3000, 1000)):
            w, h = wan_quality.aspect_size(sw, sh, 960, 960)
            self.assertEqual((w % 16, h % 16), (0, 0))
            self.assertLessEqual(w * h, 960 * 960)
            self.assertGreater(w * h, 0.88 * 960 * 960)
            self.assertLess(abs(w / h / (sw / sh) - 1), 0.04)

    def test_orientation_and_transparency(self):
        import io
        from PIL import Image

        im = Image.new("RGB", (40, 20), "red")
        exif = im.getexif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        im.save(buf, "jpeg", exif=exif)
        self.assertEqual(wan_quality.open_rgb(Image.open(buf)).size, (20, 40))
        clear = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        self.assertEqual(wan_quality.open_rgb(clear).getpixel((0, 0)), (255, 255, 255))

    def test_modes(self):
        from PIL import Image

        im = Image.new("RGB", (1600, 800))
        self.assertEqual(wan_quality.fit_image(im, 480, 480, "crop")[1:3], (480, 480))
        self.assertIn("removes 50 %", wan_quality.fit_image(im, 480, 480, "crop")[3])
        out, w, h, _ = wan_quality.fit_image(im, 480, 480, "aspect")
        self.assertEqual(out.size, (w, h))
        self.assertAlmostEqual(w / h, 2, delta=0.1)
        self.assertEqual(wan_quality.fit_image(im, 480, 480, "pad")[0].size, (480, 480))


class Schedule(unittest.TestCase):
    def test_distill(self):
        got = wan_quality.distill_sigmas(4, 5.0)
        for a, b in zip(got, (1.0, 0.9375, 0.83333, 0.625)):
            self.assertAlmostEqual(a, b, places=4)


class Guard(unittest.TestCase):
    def make(self, chunk=8192, budget=5.0):
        cfg = types.SimpleNamespace(chunk=chunk)
        return wan_quality.DenoiseGuard(None, budget, lambda c: 2 + c / 8192, cfg, "cpu", log=lambda *_: None), cfg

    def test_target(self):
        g, _ = self.make()
        self.assertEqual(g.target(None), 3.9)                 # need 3.0 + 0.9
        self.assertEqual(g.target(3.5), 3.5)                  # physically free VRAM wins
        self.assertEqual(g.target(1.0), 3.3)                  # but never below the need itself
        self.assertEqual(self.make(budget=3.2)[0].target(None), 3.2)

    def test_oom_repeats_the_same_step(self):
        g, cfg = self.make()
        seen = []

        class M:
            def forward(self, x):
                seen.append((cfg.chunk, x))
                if cfg.chunk > 2048:
                    raise torch.OutOfMemoryError("test")
                return x + 1

        m = M()
        g.wrap(m)
        self.assertEqual(m.forward(1), 2)
        self.assertEqual(seen, [(8192, 1), (4096, 1), (2048, 1)])
        self.assertEqual(len(g.fallbacks), 2)
        cfg.chunk = 1024
        m.__class__.forward = None
        g2, cfg2 = self.make(chunk=1024)

        class Bad:
            def forward(self):
                raise torch.OutOfMemoryError("always")

        b = Bad()
        g2.wrap(b)
        with self.assertRaises(torch.OutOfMemoryError):
            b.forward()
        self.assertEqual(g2.stats["oom_retries"], 1)          # one retry with the full budget, then give up


class Rife4(unittest.TestCase):
    def test_batched_4x_order_and_count(self):
        import numpy as np
        import tempfile
        from unittest import mock
        import wan_interpolation as wi

        calls = []

        def fake(frames, root, exe, model, midpoint, progress, log):
            calls.append(len(frames))
            for i, (a, b) in enumerate(zip(frames, frames[1:])):
                yield a
                yield ((a.astype(int) + b) // 2).astype(np.uint8)
            yield frames[-1]

        frames = [np.full((32, 32, 3), 40 * i, np.uint8) for i in range(4)]
        with tempfile.TemporaryDirectory() as t, mock.patch.object(wi, "batch2", fake), \
                mock.patch.object(wi, "runtime", lambda *a: (Path("x"), "rife-v4.6")):
            out = Path(t) / "a.mp4"
            wi.render(frames, out, 16, 4, batch=True, crf=17, log=lambda *_: None)
            import imageio.v3 as iio
            v = iio.imread(out)
        self.assertEqual(calls, [4, 7])
        self.assertEqual(len(v), 13)
        self.assertTrue(np.allclose(v.mean((1, 2, 3)), np.arange(13) * 10, atol=2))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TinyGpu(unittest.TestCase):
    def test_empty_step_limits_and_restore(self):
        import wan_vram

        gov = wan_vram.VramGovernor(hard_cap=True, log=lambda *_: None)
        budget = gov.setup(torch.device("cuda"))
        cfg = types.SimpleNamespace(chunk=1024)
        g = wan_quality.DenoiseGuard(gov, budget, lambda c: 0.1, cfg, torch.device("cuda"), headroom_gb=0.1,
                                     log=lambda *_: None)
        g.before_step()
        with self.assertRaises(torch.OutOfMemoryError):
            torch.empty(900 * 2**20, dtype=torch.uint8, device="cuda")
        g.restore()
        x = torch.empty(900 * 2**20, dtype=torch.uint8, device="cuda")
        del x
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
