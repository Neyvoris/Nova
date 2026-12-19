"""Round V11-V15 CPU-only tests for the Nova video engine (no model, no GPU, no CUDA context).

Run with the video worker's Python environment (it has torch, diffusers, comfy_kitchen, scipy):
  <video env>\\Scripts\\python.exe -m unittest tools\\selftest\\test_video_v11_v15.py -v

What is covered: profile defaults and precedence, FP8 eligibility/counters/fallbacks on CPU, attention
run-time fallback, residency planner and rebalance arithmetic, VAE tile geometry, tile progress and
OOM step-down on a tiny random-weight VAE, auto controller rules (never scales small tests to 720p),
history ingestion of real bench folders, live ETA, SSIM/PSNR, REPORT.md reference fallback and the
cross-folder comparison, eager expert release, controller/worker/Hermes wiring.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
import weakref
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # CPU only, even on the GPU machine
TOOLS = Path(__file__).resolve().parents[1]
NOVA = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import torch  # noqa: E402

BENCH = NOVA / "outputs" / "wan" / "bench"
BACKUP = NOVA / "backup-video-v11-v15-2026-12-19" / "tools" / "wan_video.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Profiles(unittest.TestCase):
    def test_quality_defaults_unchanged(self):
        """Every pre-V11 option keeps its pre-V11 default (quality = existing behaviour)."""
        import wan_video

        if not BACKUP.is_file():
            self.skipTest("backup of the pre-V11 wan_video.py not found")
        old = _load(BACKUP, "wan_video_pre_v11")
        a_old = vars(old.parse(["--image", "x.png"]))
        a_new = vars(wan_video.parse(["--image", "x.png"]))
        for k, v in a_old.items():
            self.assertEqual(a_new[k], v, f"default of {k} changed")
        self.assertEqual(a_new["speed_profile"], "quality")
        self.assertFalse(a_new["fp8_matmul"])
        self.assertEqual(a_new["vae_tiling"], "default")
        self.assertEqual(a_new["vae_dtype"], "fp32")

    def test_profiles_and_explicit_flags(self):
        import wan_video

        b = wan_video.parse(["--image", "x", "--speed-profile", "balanced"])
        self.assertEqual((b.weight_stream, b.attention, b.fp8_matmul, b.allow_approximate),
                         ("custom", "cudnn", False, False))
        t = wan_video.parse(["--image", "x", "--speed-profile", "turbo"])
        self.assertEqual(t.speed_profile, "turbo-fp8")
        self.assertTrue(t.fp8_matmul and t.allow_approximate)
        e = wan_video.parse(["--image", "x", "--speed-profile", "turbo-fp8", "--attention=efficient",
                             "--weight-stream", "diffusers"])
        self.assertEqual((e.attention, e.weight_stream), ("efficient", "diffusers"))
        with self.assertRaises(ValueError):
            import wan_profiles

            wan_profiles.normalize("ludicrous")

    def test_resident_blocks_parse(self):
        import wan_video

        self.assertEqual(wan_video.parse(["--image", "x", "--resident-blocks", "4"]).resident_blocks, 4)
        self.assertEqual(wan_video.parse(["--image", "x", "--resident-blocks", "auto"]).resident_blocks, "auto")


class FakeInput:
    def __init__(self, dev="cuda", n=10):
        self.device = torch.device("cpu") if dev == "cpu" else type("D", (), {"type": dev})()
        self._n = n

    def numel(self):
        return self._n


class Fp8(unittest.TestCase):
    def _linear(self, out_f=32, in_f=48):
        from comfy_kitchen.tensor import QuantizedTensor
        from diffusers.quantizers.comfy.utils import ComfyLinear

        torch.manual_seed(0)
        lin = ComfyLinear(in_f, out_f, bias=True)
        w = torch.randn(out_f, in_f)
        lin.weight = torch.nn.Parameter(QuantizedTensor.from_float(w, "TensorCoreFP8Layout"), requires_grad=False)
        return lin

    def test_eligibility_reasons(self):
        import wan_fp8

        lin = self._linear()
        self.assertEqual(wan_fp8.eligibility(lin, FakeInput("cpu")), "cpu_device")
        self.assertIsNone(wan_fp8.eligibility(lin, FakeInput("cuda"), cc=(8, 9)))
        self.assertEqual(wan_fp8.eligibility(lin, FakeInput("cuda"), cc=(8, 6)), "sm<89")
        self.assertEqual(wan_fp8.eligibility(lin, FakeInput("cuda", 0), cc=(8, 9)), "empty_input")
        odd = self._linear(out_f=30)
        self.assertEqual(wan_fp8.eligibility(odd, FakeInput("cuda"), cc=(8, 9)), "shape_n%16")
        plain = torch.nn.Linear(16, 16)
        self.assertEqual(wan_fp8.eligibility(plain, FakeInput("cuda"), cc=(8, 9)), "not_fp8_weight")

    def test_counters_bf16_and_fp8_fallback_on_cpu(self):
        import wan_fp8

        lin = self._linear()
        x = torch.randn(5, 48)
        self.assertEqual(wan_fp8.install("bf16", log=lambda *a: None), "bf16")
        ref = lin(x)
        self.assertEqual(wan_fp8.STATS["bf16_dequant"], 1)
        wan_fp8.install("fp8", log=lambda *a: None)
        got = lin(x)
        s = wan_fp8.snapshot()
        self.assertEqual(s["fp8_gemm"], 0)
        self.assertEqual(s["bf16_fallback"], 1)
        self.assertEqual(s["reasons"], {"cpu_device": 1})
        self.assertTrue(torch.equal(ref, got), "the BF16 fallback must equal the exact BF16 path")
        wan_fp8.install("bf16", log=lambda *a: None)


class AttentionFallback(unittest.TestCase):
    def test_runtime_fallback_counts_and_matches(self):
        import torch.nn.functional as F
        import wan_attention
        from torch.nn.attention import SDPBackend

        att = wan_attention.Attention("cudnn", log=lambda *a: None)
        att.resolved, att.backends = "cudnn", [SDPBackend.CUDNN_ATTENTION]
        q, k, v = (torch.randn(1, 8, 2, 16) for _ in range(3))
        real = F.scaled_dot_product_attention
        calls = {"n": 0}

        def fake(qt, kt, vt, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("No available kernel")
            with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]):
                return real(qt, kt, vt)

        F.scaled_dot_product_attention = fake
        try:
            out = att(q, k, v)
        finally:
            F.scaled_dot_product_attention = real
        ref = real(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))
        self.assertEqual(att.stats["fallback_calls"], 1)
        self.assertEqual(sum(att.stats["reasons"].values()), 1)

    def test_strict_mode_raises(self):
        import torch.nn.functional as F
        import wan_attention
        from torch.nn.attention import SDPBackend

        att = wan_attention.Attention("cudnn", log=lambda *a: None, fallback=False)
        att.resolved, att.backends = "cudnn", [SDPBackend.CUDNN_ATTENTION]
        real = F.scaled_dot_product_attention

        def boom(*a, **k):
            raise RuntimeError("No available kernel")

        F.scaled_dot_product_attention = boom
        try:
            with self.assertRaises(RuntimeError):
                att(*(torch.randn(1, 4, 2, 8) for _ in range(3)))
        finally:
            F.scaled_dot_product_attention = real


class Residency(unittest.TestCase):
    def test_plan_arithmetic(self):
        import wan_residency as r

        p = r.plan_residency(budget_gb=6.44, block_gb=0.3677, n_blocks=40, activation_gb=1.0)
        fixed = 0.35 + 2 * 0.3677 + 1.0 + 0.35 + 0.5 + 0.4
        self.assertEqual(p.resident, int((6.44 * 0.92 - fixed) // 0.3677))
        self.assertEqual((p.slots, p.prefetch), (2, 1))
        none = r.plan_residency(budget_gb=6.44, block_gb=0.3677, n_blocks=40, activation_gb=5.0)
        self.assertEqual(none.resident, 0)
        capped = r.plan_residency(budget_gb=40, block_gb=0.3677, n_blocks=40, activation_gb=1.0)
        self.assertEqual(capped.resident, 38)
        tri = r.plan_residency(budget_gb=6.44, block_gb=0.3677, n_blocks=40, activation_gb=1.0, triple_buffer=True)
        self.assertEqual((tri.slots, tri.prefetch), (3, 2))

    def test_rebalance(self):
        import wan_residency as r

        self.assertEqual(r.rebalance_target(0, 40, 2, 0.36, 6.44, 4.0, 3.0)[0], 4)      # promote, step-capped
        self.assertEqual(r.rebalance_target(2, 40, 2, 0.36, 6.44, 6.3, 3.0)[0], 1)      # over budget -> demote
        self.assertEqual(r.rebalance_target(4, 40, 2, 0.36, 6.44, 4.0, 0.1)[0], 2)      # other processes grew
        self.assertEqual(r.rebalance_target(38, 40, 2, 0.36, 30.0, 4.0, 20.0)[0], 38)  # capped at n - slots


class VaeTiles(unittest.TestCase):
    def test_default_geometry_and_cost(self):
        import wan_vae

        d = wan_vae.default_plan(480, 832)
        self.assertEqual((d.rows, d.cols, d.tile_h, d.stride_h), (3, 5, 256, 192))
        self.assertAlmostEqual(d.area_factor, 1.656, places=3)
        d7 = wan_vae.default_plan(720, 1280)
        self.assertEqual(d7.tiles, 28)
        self.assertAlmostEqual(d7.area_factor, 1.647, places=3)

    def test_even_split_has_no_sliver(self):
        import wan_vae

        for size in (480, 720, 832, 1280):
            for n in range(1, 7):
                tile, stride = wan_vae.even_split(size, n, 64)
                self.assertEqual(len(wan_vae.grid(size, tile, stride)), n, (size, n))
                self.assertEqual(stride % 8, 0)
                self.assertGreaterEqual((n - 1) * stride + tile, size)

    def test_auto_is_cheaper_and_respects_budget(self):
        import wan_vae

        for (w, h) in ((832, 480), (1280, 720)):
            d = wan_vae.default_plan(h, w)
            for budget in (2.0, 4.0, 6.0):
                a = wan_vae.tile_plan(w, h, "auto", budget)
                self.assertLessEqual(a.area_factor, d.area_factor)
                if a.mode == "auto":
                    self.assertLessEqual(a.est_decode_gb, budget + 1e-6)
        self.assertEqual(wan_vae.tile_plan(832, 480, "default").as_dict(), wan_vae.default_plan(480, 832).as_dict())
        x = wan_vae.tile_plan(832, 480, "480x448:64")
        self.assertEqual((x.tile_h, x.tile_w, x.stride_h, x.stride_w), (480, 448, 416, 384))

    def _tiny_vae(self):
        from diffusers import AutoencoderKLWan

        torch.manual_seed(0)
        v = AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1, attn_scales=[],
                             temperal_downsample=[False, True, True]).eval()
        return v

    def test_progress_counts_real_calls_and_default_equals_diffusers(self):
        import wan_vae

        vae = self._tiny_vae()
        z = torch.randn(1, 16, 2, 12, 16)            # 2 latent frames -> 5 video frames, 96x128 px
        with torch.inference_mode():
            vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64,
                              tile_sample_stride_height=48, tile_sample_stride_width=48)
            ref = vae.decode(z, return_dict=False)[0]
            prog = wan_vae.Progress(vae)
            plan = wan_vae.tile_plan(128, 96, "64x64:16")
            out, rec = wan_vae.run_adaptive(vae, lambda: vae.decode(z, return_dict=False)[0], 128, 96, 5, "decode",
                                            "64x64:16", 2.0, progress=prog, log=lambda *a: None, first_plan=plan)
        self.assertTrue(torch.equal(ref, out), "same tile geometry must give the identical result")
        self.assertEqual(rec["attempts"][0]["progress"]["calls"], wan_vae.calls_for(plan, 5, "decode"))
        self.assertEqual(rec["attempts"][0]["progress"]["calls"], plan.tiles * 2)
        prog.close()

    def test_oom_steps_down(self):
        import wan_vae

        vae = self._tiny_vae()
        z = torch.randn(1, 16, 2, 12, 16)
        state = {"n": 0}

        def flaky():
            state["n"] += 1
            if state["n"] == 1:
                raise torch.OutOfMemoryError("fake OOM")
            return vae.decode(z, return_dict=False)[0]

        with torch.inference_mode():
            out, rec = wan_vae.run_adaptive(vae, flaky, 128, 96, 5, "decode", "off", 4.0, log=lambda *a: None)
        self.assertEqual(len(rec["attempts"]), 2)
        self.assertFalse(rec["attempts"][0]["ok"])
        self.assertTrue(rec["attempts"][1]["ok"])
        self.assertTrue(wan_vae.finite(out))


class AutoController(unittest.TestCase):
    def test_exact_never_approximate_and_no_extrapolation(self):
        import wan_autotune as at

        hist = [{"ok": True, "tokens": at.latent_tokens(832, 480, 49), "steps": 4, "total_s": 200.0,
                 "weight_stream": "custom", "attention": "sage-int8(approx)", "peak_alloc_gb": 3.4},
                {"ok": True, "tokens": at.latent_tokens(832, 480, 49), "steps": 4, "total_s": 230.0,
                 "weight_stream": "custom", "attention": "cudnn"}]
        r = at.recommend(1280, 720, 81, pref="exact", budget_gb=6.4, history=hist)
        self.assertFalse(r["fp8_matmul"])
        self.assertEqual(r["attention"], "auto")
        self.assertEqual(r["vae_tiling"], "default")
        self.assertFalse(r["verified_same_size"])            # 480p history is NOT used for 720p
        self.assertFalse(r["eta"]["measured"])
        f = at.recommend(1280, 720, 81, pref="fast", budget_gb=6.4, history=hist)
        self.assertNotEqual(f["attention"], "sage")           # sage only with same-size evidence
        f2 = at.recommend(832, 480, 49, pref="fast", budget_gb=6.4, history=hist)
        self.assertEqual(f2["attention"], "sage")
        self.assertTrue(f2["verified_same_size"])
        self.assertTrue(f2["fp8_matmul"])

    def test_ingest_real_bench_and_estimate(self):
        import wan_autotune as at

        folder = BENCH / "20261219-225158"
        if not folder.is_dir():
            self.skipTest("bench folder of 2026-12-19 not present")
        recs = at.ingest_bench(folder)
        self.assertEqual(len(recs), 2)
        self.assertEqual({r["tokens"] for r in recs}, {20280})
        self.assertEqual(sorted(r["total_s"] for r in recs), [247.6, 261.9])
        est = at.estimate_time(832, 480, 49, history=recs)
        self.assertTrue(est["measured"])
        self.assertAlmostEqual(est["seconds"], (247.6 + 261.9) / 2, delta=0.06)

    def test_live_eta(self):
        import wan_video

        e = wan_video._Eta(time.perf_counter() - 100, steps=4)
        e.encode_s, e.load_s = 24.0, 5.0
        r = e.after_step([30.0, 28.0], 2, False, 2)
        self.assertAlmostEqual(r["eta_s"], 29.0 * 2 + 0 + 1.7 * 24.0 + 2.0, places=1)
        self.assertGreater(r["eta_err_s"], 0)
        self.assertTrue(0 < r["progress_pct"] < 100)


class BenchReport(unittest.TestCase):
    def test_ssim_psnr(self):
        import numpy as np
        import wan_bench

        rng = np.random.default_rng(0)
        a = rng.uniform(0, 255, (3, 32, 32, 3))
        self.assertAlmostEqual(wan_bench.ssim_frames(a, a), 1.0, places=9)
        s_small = wan_bench.ssim_frames(a, np.clip(a + rng.normal(0, 10, a.shape), 0, 255))
        s_big = wan_bench.ssim_frames(a, np.clip(a + rng.normal(0, 60, a.shape), 0, 255))
        self.assertLess(s_big, s_small)
        self.assertLess(s_small, 1.0)

    def _fake_folder(self, root, name, engines, extra=None, seed=1, noise=0.0):
        import imageio.v3 as iio
        import numpy as np

        f = Path(root) / name
        f.mkdir()
        (f / "prompt.txt").write_text("robot", encoding="utf-8")
        (f / "settings.json").write_text(json.dumps({"seed": seed, "image": "x.png", "fps": 16,
                                                     "extra": extra or []}), encoding="utf-8")
        rng = np.random.default_rng(seed)
        base = rng.uniform(0, 255, (5, 64, 64, 3)).astype("uint8")
        lines = []
        for i, eng in enumerate(engines):
            vid = np.clip(base.astype(float) + noise * i, 0, 255).astype("uint8")
            out = f / f"c1-{eng}.mp4"
            iio.imwrite(str(out), vid, fps=16, codec="libx264")
            lat = f / f"c1-{eng}.latents.pt"
            torch.save(torch.ones(1, 4, 2, 4, 4) * (1 + 0.01 * i), lat)
            lines.append(json.dumps({"case": 1, "engine": eng, "rep": 1, "width": 64, "height": 64, "frames": 5,
                                     "stable": True, "total_seconds": 100.0 - 10 * i, "out": str(out),
                                     "latents": str(lat), "stages": {"denoise_total": 50.0}}))
        (f / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return f

    def test_reference_is_optimized_without_baseline(self):
        import wan_bench

        with tempfile.TemporaryDirectory() as tmp:
            f = self._fake_folder(tmp, "a", ["optimized", "optimized-custom-stream"], noise=3)
            text = wan_bench.compare([f])
            rows = [ln for ln in text.splitlines() if ln.startswith("| 64x64x5 | optimized |")]
            self.assertEqual(len(rows), 1, text)                       # the table is no longer empty
            self.assertIn("| 10.0 | 10.0 |", rows[0])                  # saved s and saved %

    def test_cross_folder_same_inputs_only(self):
        import wan_bench

        with tempfile.TemporaryDirectory() as tmp:
            a = self._fake_folder(tmp, "a", ["optimized"])
            b = self._fake_folder(tmp, "b", ["optimized-custom-stream"], extra=["--attention", "cudnn"])
            c = self._fake_folder(tmp, "c", ["optimized-custom-stream"], seed=2)      # other seed: other group
            text = wan_bench.compare([a, b, c])
            self.assertIn("optimized-custom-stream --attention cudnn", text)
            rows = [ln for ln in text.splitlines() if ln.startswith("| 64x64x5 |")]
            self.assertEqual(len(rows), 1, text)
            self.assertIn("| 1.0 |", rows[0])                          # identical frames -> SSIM 1.0


class ExpertRelease(unittest.TestCase):
    def test_eager_release_drops_tensors_and_cycles(self):
        import types as t

        import wan_video

        class Blk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(256, 256)

            def forward(self, x):
                return self.lin(x)

        m = torch.nn.Sequential(Blk(), Blk())
        for b in m:
            b.forward = t.MethodType(lambda self, x: self.lin(x), b)       # the chunked-block style cycle
        ref = weakref.ref(m[0].lin.weight)
        holder = m                                                          # like diffusers' current_model
        rec = wan_video.release_expert(m, "eager")
        gc.collect()
        self.assertIsNone(ref(), "weights must be freed while the module object is still referenced")
        self.assertEqual(rec["released_bytes"], 2 * (256 * 256 + 256) * 4)
        self.assertIsNone(holder[0].lin.weight)


class Wiring(unittest.TestCase):
    def test_worker_passes_profile(self):
        sys.path.insert(0, str(NOVA / "multimodal" / "workers"))
        import video_worker
        import wan_video

        seen = {}

        def fake_generate(args, hooks=None):
            seen["args"] = args
            raise RuntimeError("stop")

        orig = wan_video.generate
        wan_video.generate = fake_generate
        try:
            job = {"id": "j", "image": "x.png", "prompt": "p", "width": 832, "height": 480, "out": "o.mp4",
                   "speed_profile": "balanced", "quality_pref": "exact", "engine_args": ["--attention", "efficient"]}
            with self.assertRaises(RuntimeError):
                video_worker.run_job(job, (lambda: False, None, lambda *a: None, lambda *a: None))
        finally:
            wan_video.generate = orig
        a = seen["args"]
        self.assertEqual((a.speed_profile, a.weight_stream, a.attention), ("balanced", "custom", "efficient"))

    def test_controller_profile_validation_and_heartbeat_keys(self):
        sys.path.insert(0, str(NOVA / "multimodal"))
        import video_guard
        from controller import Controller

        self.assertEqual(Controller._speed_profile(Controller, "turbo"), "turbo-fp8")
        self.assertIsNone(Controller._speed_profile(Controller, None))
        with self.assertRaises(ValueError):
            Controller._speed_profile(Controller, "warp")
        hb = video_guard.summarize_heartbeat({"eta_s": 10, "eta_err_s": 2, "profile": "balanced", "vae_done": 3,
                                              "vae_total": 9, "junk": 1})
        self.assertEqual(hb, {"eta_s": 10, "eta_err_s": 2, "profile": "balanced", "vae_done": 3, "vae_total": 9})

    def test_hermes_models_map_to_profiles(self):
        src = (NOVA / "multimodal" / "hermes" / "video_gen" / "nova-local" / "__init__.py").read_text(encoding="utf-8")
        for suffix in ("balanced", "turbo-fp8", "auto"):
            self.assertIn(f"wan2.2-i2v-a14b-uncensored-lightx2v-{suffix}", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
