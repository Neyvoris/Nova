"""Compare Wan VAE decode tile sizes using saved latents. Dry run by default."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", required=True, help="Trusted local .latents.pt file from Wan")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=49)
    parser.add_argument("--tiles", nargs="+", default=["480x480", "448x448", "416x416", "384x384"])
    parser.add_argument("--precisions", nargs="+", choices=("fp32","bf16","fp16"), default=["fp32"])
    parser.add_argument("--run", action="store_true", help="Load the VAE and run the GPU benchmark")
    args = parser.parse_args()
    path = Path(args.latents)
    if not path.is_file():
        parser.error(f"Latents file does not exist: {path}")
    if not args.run:
        print(f"DRY RUN: {path}, {args.width}x{args.height}, {args.frames} frames, tiles {args.tiles}")
        print("Use --run to load the VAE and measure GPU decoding.")
        return
    import torch
    import wan_vae
    from diffusers import AutoencoderKLWan
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    support = (Path(os.environ["WAN_ROOT"]) if os.environ.get("WAN_ROOT") else __import__("wan_video").ROOT) / "diffusers"
    latents = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(latents, torch.Tensor) or latents.ndim != 5:
        raise ValueError("Expected a five-dimensional latent tensor")
    if latents.shape[2] != (args.frames - 1) // 4 + 1:
        raise ValueError("Frame count does not match latent tensor")
    out = Path("outputs/wan/vae-bench") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    vae = AutoencoderKLWan.from_pretrained(str(support), subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    vae.enable_tiling()
    vae.to("cuda")
    reference = None
    results = []
    with torch.inference_mode():
        lat = latents.to(device="cuda", dtype=vae.dtype)
        mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, vae.config.z_dim, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device="cuda").view(1, vae.config.z_dim, 1, 1, 1)
        z = lat * std + mean
        for dtype,mode in ((d,m) for d in args.precisions for m in args.tiles):
            dt = wan_vae.set_dtype(vae,dtype)
            sample = z.to(dt)
            video = current = None
            torch.cuda.synchronize()
            print(f"Decoding with {mode}...", flush=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            try:
                video, record = wan_vae.run_adaptive(vae, lambda: vae.decode(sample, return_dict=False)[0],
                    args.width, args.height, args.frames, "decode", mode, 4.0, dtype=dtype)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                current = video.float().cpu()
                if not torch.isfinite(current).all():
                    raise ValueError("Non-finite decoded output")
                diff = 0.0 if reference is None else float((current - reference).abs().mean())
                if reference is None:
                    reference = current
                layout = record["plan"]
                # Compare gradients at actual tile boundaries to the same positions in the reference.
                seams = []
                for axis,stride in ((-1,layout["stride_w"]),(-2,layout["stride_h"])):
                    for pos in range(stride,current.shape[axis],stride):
                        if not layout["tiling"]:
                            break
                        grad = current.select(axis,pos)-current.select(axis,pos-1)
                        ref_grad = reference.select(axis,pos)-reference.select(axis,pos-1)
                        seams.append(float((grad-ref_grad).abs().mean()))
                result = {"tile": mode, "seconds": seconds, "peak_alloc_gib": torch.cuda.max_memory_allocated()/2**30,
                          "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
                          "mean_absolute_difference_vs_first": diff, "plan": record,
                          "worst_seam_gradient_mae_vs_first": max(seams,default=None)}
                del video, current
            except (torch.cuda.OutOfMemoryError, ValueError) as error:
                result = {"tile": mode, "error": str(error)}
                vae.clear_cache()
            result["precision"] = dtype
            video = current = None
            results.append(result)
            (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps(result, default=str), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print(f"Results: {out.resolve()}")

if __name__ == "__main__":
    main()
