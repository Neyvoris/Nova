"""CPU-only V19.2 regression tests. No weights or GPU operations."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import wan_autotune as auto
import wan_highres as hr
import wan_interpolation as rife
import wan_video as video
import wan_bench as bench


class Tests(unittest.TestCase):
    def test_balanced_4x(self):
        a=video.parse(bench.ENGINES["v19.3-balanced"])
        self.assertEqual((a.attention,a.temporal,a.interpolate,a.attention_fallback),("sage","sparse",4,False))
        self.assertEqual(hr.native_frames(bench.CASES[11][2],a.interpolate),33)

    def test_restore_profiles(self):
        for name,n in (("v19.4-control",33),("v19.4-restore",65)):
            a=video.parse(bench.ENGINES[name]+["--frames","129","--width","960","--height","960"])
            self.assertEqual((a.fp8_matmul,a.temporal,a.attention),(False,"dense","efficient"))
            self.assertEqual(hr.native_frames(a.frames,a.interpolate),n)

    def test_restore_batches(self):
        from PIL import Image
        data=np.asarray([np.full((8,8,3),i*2,np.uint8) for i in range(65)])
        def fake(cmd,**kw):
            src,dst=Path(cmd[cmd.index("-i")+1]),Path(cmd[cmd.index("-o")+1])
            for i,f in enumerate(sorted(src.glob("*.png"))):
                with Image.open(f) as im:
                    a=np.asarray(im)
                for k in (0,1):
                    Image.fromarray(a+k).save(dst/f"{2*i+k:08}.png")
        for backend in (fake,OSError("mock failure")):
            progress=[]
            with tempfile.TemporaryDirectory() as d,patch("subprocess.run",side_effect=backend):
                frames=list(rife.batch2(data,Path(d),Path(d)/"mock","rife-v4.6",lambda a,b:a+1,progress.append,lambda msg:None))
            self.assertEqual([x[0,0,0] for x in frames],list(range(129)))
            self.assertEqual(progress,list(range(1,65)))

    def test_frames(self):
        for f,m,n in ((81,2,41),(81,4,21),(49,2,25),(33,2,17),(161,2,81)):
            self.assertEqual(hr.native_frames(f,m),n)
        for f,m in ((77,2),(80,1),(3,4),(81,3)):
            with self.assertRaises(ValueError):
                hr.native_frames(f,m)

    def test_plan(self):
        for w,h in ((720,320),(608,608),(832,480),(1024,576),(1280,720),(1024,1024),(1200,1200),(1280,1280)):
            p=hr.plan(w,h,81)
            self.assertEqual(p["dense_cost"]["tokens"],21*(w//16)*(h//16))
        self.assertEqual(hr.plan(960,960,81,2)["dense_cost"]["tokens"],39600)

    def test_cli(self):
        for name,factor,mode in (("native",1,"dense"),("highres",1,"dense"),("sparse",1,"sparse"),
                                 ("interpolation",2,"dense"),("turbo",2,"sparse"),("auto",1,"dense")):
            args=video.parse(bench.ENGINES["v19.2-"+name])
            self.assertEqual((args.interpolate,args.temporal),(factor,mode))
            self.assertEqual(args.resident_blocks,0)
        self.assertEqual(video.parse(["--speed-profile","v19.1"]).temporal,"dense")
        self.assertEqual(video.parse(["--speed-profile","v19.2-turbo","--interpolate","4"]).interpolate,4)

    def test_backend(self):
        def row(name,ms):
            return dict(requested=name,resolved=name,gpu="test",torch_version="1",
                        tokens=11700,queries=11700,reference="cudnn",cosine=.9999,repeats=3,median_ms=ms)
        rows=[row("cudnn",10),row("efficient",7),row("sage",2)]
        self.assertEqual(hr.choose_backend(rows,11700,11700,"test","1"),"efficient")
        self.assertIsNone(hr.choose_backend(rows,11700,8192,"test","1"))
        rows[1]["cosine"]=.97
        self.assertIsNone(hr.choose_backend(rows,11700,11700,"test","1"))

    def test_baseline(self):
        rec=dict(ok=True,peak_shared_gb=1.076,shared_baseline_gb=1.076,shared_initial_gb=.08)
        self.assertIsNone(auto.rejection(rec))
        for delta in (dict(peak_shared_gb=1.83),dict(shared_baseline_gb=2.2,peak_shared_gb=2.2),
                      dict(shared_initial_gb=1.0)):
            self.assertIn("spill",auto.rejection(dict(rec,**delta)))
        self.assertIn("OOM",auto.rejection(dict(rec,error="CUDA OOM")))

    def test_ranges(self):
        for frames in (5,11,21):
            for d in (.25,.35,.5,.75,1.):
                for i in range(0,frames*10,13):
                    j=min(i+13,frames*10)
                    spans=hr.bounds(i,j,frames*10,10,d,"sparse")
                    ids=[x for a,b in spans for x in range(a,b)]
                    self.assertEqual(ids,sorted(set(ids)))
                    self.assertTrue(set(range(i,j)).issubset(ids))
                    self.assertLess(max(ids),frames*10)

    def test_sparse(self):
        t=hr.Temporal("sparse",2,.5,dense_every=5)
        k=torch.arange(20).reshape(1,20,1,1).float()
        q=k[:,12:14]
        selected=[]
        def inspect(q,k,v):
            selected.append(k)
            return q
        t.call(inspect,q,k,k,slice(12,14),1)
        out=selected[0]
        self.assertEqual(out.numel(),10)
        self.assertEqual(out[0,0].item(),0)
        self.assertIs(t.call(lambda q,k,v:k,q,k,k,slice(12,14),5),k)
        def fail_short(q,keys,values):
            if keys.size(1)<20:
                raise RuntimeError("unsupported")
            return keys
        self.assertIs(t.call(fail_short,q,k,k,slice(12,14),1),k)
        self.assertTrue(t.disabled)

    def test_interpolate(self):
        data=[np.full((8,8,3),v,np.uint8) for v in (0,40,80)]
        for m in (2,4):
            seq=list(rife.interpolate(data,m,lambda a,b:(a+b)//2))
            self.assertEqual([x[0,0,0] for x in seq],list(range(0,81,40//m)))
        data[-1][:]=255
        seq=list(rife.interpolate(data[1:],2,None))
        self.assertEqual(seq[1][0,0,0],40)

    def test_missing_rife(self):
        with tempfile.TemporaryDirectory() as d,patch.dict("os.environ",{"NOVA_RIFE_DIR":d}):
            with self.assertRaises(FileNotFoundError):
                rife.runtime()

    def test_cpu_block(self):
        import wan_blocks
        from diffusers.models.transformers.transformer_wan import WanTransformerBlock, WanRotaryPosEmbed
        torch.manual_seed(9)
        b = WanTransformerBlock(128,256,1,"rms_norm_across_heads",True,1e-6,None).eval()
        b._nova_index=1
        rope=WanRotaryPosEmbed(128,(1,2,2),1024)(torch.zeros(1,16,5,4,4))
        x,enc,emb=torch.randn(1,20,128),torch.randn(1,7,128),torch.randn(1,6,128)
        with torch.inference_mode():
            def run(**opts):
                b._nova_cfg=wan_blocks.BlockConfig(**opts)
                return wan_blocks.chunked_forward(b,x.clone(),enc,emb,rope)
            ref=run()
            self.assertTrue(torch.equal(ref,run(reuse_kv=True)))
            sparse=run(chunk=4,temporal=hr.Temporal("sparse",4,.5))
            self.assertTrue(torch.isfinite(sparse).all())
            self.assertFalse(torch.equal(sparse,ref))
            torch.testing.assert_close(run(chunk=4,temporal=hr.Temporal("window",4,1)),ref,atol=1e-5,rtol=1e-5)

    def test_vae_history(self):
        import wan_vae
        base=wan_vae.history_plan(720,320,49,5,"fp32","decode",[],"test")
        geom=[base.tile_h,base.tile_w,base.stride_h,base.stride_w]
        rec=dict(width=720,height=320,frames=49,gpu="test",
                 vae=[dict(kind="decode",dtype="fp32",geometry=geom,ok=False)])
        revised=wan_vae.history_plan(720,320,49,5,"fp32","decode",[rec],"test")
        self.assertNotEqual(base,revised)

    def test_skip_incompatible_latents(self):
        self.assertNotIn("latent_cos",bench.latent_metrics(torch.zeros(5),torch.zeros(3)))

