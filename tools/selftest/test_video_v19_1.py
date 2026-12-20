"""V19.1 model-free regression tests (CPU only: no Wan model, no GPU work, no video generation).

Run with the video env python:  python -m unittest tools.selftest.test_video_v19_1  (from G:\\ai\\Nova)."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import wan_profiles
import wan_vae
import wan_autotune
import wan_prefetch
import wan_condcache
import wan_console

try:
    import torch
except Exception:          # system python without torch: tensor tests are skipped
    torch = None

needs_torch = unittest.skipIf(torch is None, "torch not installed in this python")


class ProfileTests(unittest.TestCase):
    def _args(self, **kw):
        base = dict(speed_profile="v19.1", engine="optimized", weight_stream="diffusers", attention="auto",
                    fp8_matmul=False, allow_approximate=False, expert_release="gc", chunk="auto", resident_blocks=0,
                    residency="static", stream_slots=2, vae_tiling="default", vae_dtype="fp32",
                    memory_aware_vae="on", physical_cap="off", fp8_amax="stock", cond_cache="off",
                    frame_convert="gpu", embed_cache="on", hard_cap=True, expert_prefetch="off")
        base.update(kw)
        return SimpleNamespace(**base)

    def test_v19_profile_sets_safe_streaming(self):
        a = self._args()
        wan_profiles.apply(a, set(), log=None)
        self.assertEqual((a.resident_blocks, a.stream_slots, a.residency), (0, 2, "off"))
        self.assertEqual(a.vae_tiling, "measured")
        self.assertEqual(a.vae_dtype, "fp32")
        self.assertTrue(a.fp8_matmul and a.allow_approximate)
        self.assertEqual((a.physical_cap, a.cond_cache, a.fp8_amax), ("on", "on", "fast"))
        self.assertIn("v19.1", wan_profiles.APPROXIMATE)

    def test_v19_exact_has_no_fp8(self):
        a = self._args(speed_profile="v19.1-exact")
        wan_profiles.apply(a, set(), log=None)
        self.assertFalse(a.fp8_matmul)
        self.assertNotIn("v19.1-exact", wan_profiles.APPROXIMATE)

    def test_explicit_flags_win_and_aliases(self):
        a = self._args(cond_cache="off", vae_tiling="auto")
        wan_profiles.apply(a, {"cond_cache", "vae_tiling"}, log=None)
        self.assertEqual((a.cond_cache, a.vae_tiling), ("off", "auto"))
        self.assertEqual(wan_profiles.normalize("v19-1"), "v19.1")
        self.assertEqual(wan_profiles.normalize("quality"), "quality")
        self.assertEqual(wan_profiles.PROFILES["quality"], {})            # existing default untouched

    def test_active_optimizations_lists_v19(self):
        a = self._args()
        wan_profiles.apply(a, set(), log=None)
        opts = wan_profiles.active_optimizations(a, {"fp8_fast_amax": True, "fp8_matmul": True})
        self.assertTrue(any("conditioning" in o for o in opts))
        self.assertTrue(any("physical" in o for o in opts))
        self.assertTrue(any("approximate" in o for o in opts))


class VaeTileTests(unittest.TestCase):
    def test_720x320_two_even_tiles(self):
        p = wan_vae.measured_plan(720, 320, 4.5, kind="decode")
        self.assertEqual((p.rows, p.cols, p.tile_h, p.tile_w), (1, 2, 320, 424))
        self.assertLessEqual(wan_vae.tile_reserved_gb(320 * 424), 4.5)

    def test_smaller_budget_more_tiles_never_over_budget(self):
        last = 0
        for b in (6.0, 4.5, 3.5, 2.5, 2.0):
            p = wan_vae.measured_plan(720, 320, b, kind="decode")
            px = min(p.tile_h, 320) * min(p.tile_w, 720)
            if p.mode != "default":
                self.assertLessEqual(wan_vae.tile_reserved_gb(px), b + 1e-9)
            self.assertGreaterEqual(p.tiles, last)
            last = p.tiles

    def test_full_frame_only_when_allowed(self):
        self.assertTrue(wan_vae.measured_plan(720, 320, 9.0).tiling)
        full = wan_vae.measured_plan(720, 320, 9.0, allow_full=True)
        self.assertFalse(full.tiling)
        self.assertEqual(wan_vae.tile_plan(720, 320, "full", 9.0).tiles, 1)

    def test_v18_spill_case_not_repeated(self):
        # V18 run 20261220-020631: decode budget 5.42 GiB, "auto" picked 480x480 and decoded in 86 s (spill)
        old = wan_vae.tile_plan(832, 480, "auto", 5.42, kind="decode")
        new = wan_vae.tile_plan(832, 480, "measured", 5.42, kind="decode")
        self.assertEqual((old.tile_h, old.tile_w), (480, 480))
        self.assertLess(min(new.tile_h, 480) * min(new.tile_w, 832), 480 * 480)

    def test_named_rectangles(self):
        for spec, tiles in (("384x384", 3), ("384x448", 2), ("320x384", 6)):
            self.assertEqual(wan_vae.tile_plan(720, 320, spec).tiles, tiles)

    @needs_torch
    def test_oom_fallback_stays_measured(self):
        class FakeVae:
            def enable_tiling(self, **kw):
                self.kw = kw

            def clear_cache(self):
                pass

        calls = []

        def fn():
            calls.append(1)
            if len(calls) == 1:
                raise torch.OutOfMemoryError("fake")
            return "ok"

        out, rec = wan_vae.run_adaptive(FakeVae(), fn, 720, 320, 49, "decode", "measured", 4.5, log=lambda *a: None)
        self.assertEqual(out, "ok")
        self.assertEqual(len(rec["attempts"]), 2)
        self.assertGreater(rec["attempts"][1]["plan"]["tiles"], rec["attempts"][0]["plan"]["tiles"])


@needs_torch
class Fp8ScaleTests(unittest.TestCase):
    def test_aminmax_scale_bit_identical(self):
        import wan_fp8

        g = torch.Generator().manual_seed(7)
        for dtype in (torch.bfloat16, torch.float32, torch.float16):
            for case in range(4):
                x = (torch.randn(257, 129, generator=g) * (10 ** case)).to(dtype)
                if case == 2:
                    x[3, 4] = -x.abs().max() * 3          # negative extreme dominates
                ref = torch.amax(x.abs()) / torch.finfo(torch.float8_e4m3fn).max
                got = wan_fp8.fast_amax_scale(x, torch.float8_e4m3fn)
                self.assertEqual(ref.dtype, got.dtype)
                self.assertTrue(torch.equal(ref, got), (dtype, case))


@needs_torch
class CondCacheTests(unittest.TestCase):
    def test_roundtrip_corruption_and_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            c = wan_condcache.CondCache(d, max_entries=2, log=lambda *a: None)
            x = torch.randn(1, 3, 49, 32, 40)
            dig = wan_condcache.tensor_digest(x)
            plan = {"tiling": True, "tile_h": 320, "tile_w": 424, "stride_h": 320, "stride_w": 360}
            k1 = wan_condcache.make_key(dig, "vae", "fp32", plan)
            self.assertNotEqual(k1, wan_condcache.make_key(dig, "vae", "bf16", plan))
            self.assertNotEqual(k1, wan_condcache.make_key(dig, "vae", "fp32", dict(plan, tile_w=384)))
            y = x.clone()
            y.view(-1)[0] += 1e-3
            self.assertNotEqual(dig, wan_condcache.tensor_digest(y))
            params = torch.randn(1, 32, 13, 40, 90)
            self.assertIsNone(c.get(k1))
            self.assertTrue(c.put(k1, params, {"encode_s": 12.5}))
            got, meta = c.get(k1)
            self.assertTrue(torch.equal(got, params))
            self.assertEqual(c.stats["hits"], 1)
            self.assertAlmostEqual(c.stats["saved_s"], 12.5)
            # corruption -> miss and the entry is removed
            (Path(d) / f"{k1}.pt").write_bytes(b"garbage")
            self.assertIsNone(c.get(k1))
            self.assertFalse((Path(d) / f"{k1}.pt").exists())
            self.assertEqual(c.stats["corrupt"], 1)
            # bounded: max_entries 2
            for i in range(4):
                c.put(f"k{i}", torch.randn(10), {})
                time.sleep(0.02)
            self.assertLessEqual(len(list(Path(d).glob("*.pt"))), 2)
            self.assertEqual(list(Path(d).glob(".*.tmp")), [])

    def test_disabled_cache_never_writes(self):
        with tempfile.TemporaryDirectory() as d:
            c = wan_condcache.CondCache(Path(d) / "x", enabled=False)
            self.assertFalse(c.put("k", torch.zeros(1), {}))
            self.assertIsNone(c.get("k"))
            self.assertFalse((Path(d) / "x").exists())


class PrefetchTests(unittest.TestCase):
    def test_decision(self):
        gib = 2 ** 30
        self.assertFalse(wan_prefetch.should_start(int(14.6 * gib), 17.4)[0])     # typical: not enough RAM
        self.assertTrue(wan_prefetch.should_start(int(14.6 * gib), 22.0)[0])
        self.assertFalse(wan_prefetch.should_start(gib, None)[0])

    def test_reads_file_and_stops(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.bin"
            f.write_bytes(os.urandom(3 * 2**20))
            pf = wan_prefetch.Prefetcher([f], keep_free_gb=0.0, log=lambda *a: None)
            orig = wan_prefetch.ram_avail_gb
            wan_prefetch.ram_avail_gb = lambda: 1000.0
            try:
                self.assertTrue(pf.start())
                pf.thread.join(5)
                st = pf.stop()
            finally:
                wan_prefetch.ram_avail_gb = orig
            self.assertEqual(st["bytes"], 3 * 2**20)
            self.assertEqual(st["stopped_why"], "complete")


class AutotuneTests(unittest.TestCase):
    def _rec(self, total, key="custom,att=cudnn,fp8,vae=auto", ok=True, **kw):
        r = {"ok": ok, "tokens": 11700, "steps": 4, "total_s": total, "key": key, "width": 720, "height": 320,
             "frames": 49}
        r.update(kw)
        return r

    def test_rejections(self):
        self.assertEqual(wan_autotune.rejection(self._rec(None, ok=False, error="OutOfMemoryError: CUDA")),
                         "CUDA OOM")
        self.assertIn("spill", wan_autotune.rejection(self._rec(100, peak_shared_gb=1.8)))
        self.assertIsNone(wan_autotune.rejection(self._rec(None, ok=False, error="Cancelled by the user")))
        h = [self._rec(100), self._rec(140)]
        self.assertIn("regression", wan_autotune.rejection(h[1], h))
        other = self._rec(160, key="custom,att=cudnn,bf16")          # slower but different knobs: not a regression
        self.assertIsNone(wan_autotune.rejection(other, h + [other]))

    def test_rejected_keys_keep_keys_with_clean_runs(self):
        h = [self._rec(100), self._rec(170, peak_shared_gb=1.9),
             self._rec(None, key="custom,att=cudnn,fp8,res=6", ok=False, error="OutOfMemoryError")]
        rk = wan_autotune.rejected_keys(h, 11700)
        self.assertIn("custom,att=cudnn,fp8,res=6", rk)
        self.assertNotIn("custom,att=cudnn,fp8,vae=auto", rk)
        self.assertEqual([r["total_s"] for r in wan_autotune.clean_rows(h, 11700)], [100])

    def test_best_vae_tile_needs_two_geometries(self):
        one = [self._rec(100, vae=[{"kind": "decode", "tile": "320x424", "tiling": True, "s": 15.0, "ok": True}])]
        self.assertIsNone(wan_autotune.best_vae_tile(one, 720, 320))
        two = one + [self._rec(110, vae=[{"kind": "decode", "tile": "320x304", "tiling": True, "s": 12.0,
                                          "ok": True}])]
        self.assertEqual(wan_autotune.best_vae_tile(two, 720, 320)["tile"], "320x304")

    def test_recommend_720x320_is_safe(self):
        r = wan_autotune.recommend(720, 320, 49, 4, "fast", budget_gb=6.44, phys_budget_gb=5.9, ram_avail_gb=17,
                                   cc=(8, 9), caps={"cudnn": True}, history=[])
        self.assertEqual((r["resident_blocks"], r["stream_slots"], r["residency"]), (0, 2, "off"))
        self.assertEqual(r["vae_tiling"], "measured")
        self.assertFalse(r["eta"]["measured"])                         # no history -> labelled estimate

    def test_vae_timings_from_meta(self):
        runs = [{"kind": "decode", "dtype": "fp32", "budget_gb": 4.3,
                 "attempts": [{"plan": {"tile_h": 320, "tile_w": 424, "tiles": 2, "tiling": True}, "ok": True,
                               "s": 14.2}]}]
        self.assertEqual(wan_autotune.vae_timings(runs)[0]["tile"], "320x424")


class BenchAndConsoleTests(unittest.TestCase):
    def test_cases_and_presets(self):
        import wan_bench

        self.assertEqual(wan_bench.CASES[7], (720, 320, 49))
        self.assertEqual(wan_bench.CASES[8], (720, 320, 17))
        compat = wan_bench.ENGINES["v18-1-compat"]
        for flag in ("--vae-tiling", "--physical-cap", "--cond-cache", "--fp8-amax"):
            self.assertIn(flag, compat)
        self.assertIn("v19-1", wan_bench.APPROXIMATE_ENGINES)
        row = wan_bench.stage_row({"label": "v19-1", "total_seconds": 95.2, "stages": {"vae_encode": 9.1},
                                   "counters": {"gpu_compute_ms": 50000, "attn_ms": 12000},
                                   "cond_cache": {"hits": 1}, "embed_cache_hit": True})
        self.assertIn("hit/hit", row)
        self.assertIn("| 50.0 |", row)

    def test_console_shows_transfer_cache_active(self):
        hb = {"lifecycle": "DENOISING_HIGH", "step": 1, "steps": 4, "expert": "high", "block": 3, "blocks": 40,
              "block_display": 4, "transfer": {"h2d_gib": 7.1, "h2d_host_s": 2.3, "gpu_compute_s": 11.0,
                                               "gpu_wait_s": 0.1},
              "cache": {"text": "hit", "cond": "miss"}, "optimizations": ["custom weight streaming", "attention cudnn"],
              "heartbeat_at": time.time(), "started_at": time.time() - 30}
        text = "\n".join("".join(t for t, _ in line) for line in wan_console.build_lines(hb))
        self.assertIn("Weights", text)
        self.assertIn("Active", text)
        for line in wan_console.build_lines(hb):
            self.assertLessEqual(len("".join(t for t, _ in line)), 80)


class GovernorTests(unittest.TestCase):
    def test_tighten_lowers_never_raises_and_floors(self):
        import wan_vram

        g = wan_vram.VramGovernor(log=lambda *a: None, hard_cap=False)    # no allocator call in a CPU test
        g.budget_gb, g.total_gb = 6.44, 8.0
        self.assertEqual(g.tighten(7.0), 6.44)          # never raises the cap
        self.assertAlmostEqual(g.tighten(5.9), 5.9)
        self.assertEqual(g.tighten(2.0), 5.9)          # below the 3.5 GiB floor: cap kept, warning only
        self.assertAlmostEqual(g.tighten(4.0), 4.0)


if __name__ == "__main__":
    unittest.main()
