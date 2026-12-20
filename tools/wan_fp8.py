"""Round V13: FP8 / BF16 matmul dispatch for the Wan FP8 checkpoint, with real counters.

The checkpoint stores every transformer Linear as scaled FP8 (E4M3FN + one FP32 scale per tensor),
wrapped by diffusers' ComfyLinear around comfy_kitchen's QuantizedTensor.

  bf16 mode (exact, default)  weight.dequantize() -> BF16, F.linear in BF16 (as before Round V11).
  fp8 mode (approximate)      ComfyLinear's own path: the activation is quantised to FP8 per tensor
                              (dynamic scale) and comfy_kitchen's linear handler calls
                              torch._scaled_mm (cuBLASLt FP8 GEMM, tensor cores on SM 8.9+). If that
                              call raises, comfy_kitchen silently dequantises instead.

Round V11-V15 adds what "fp8_matmul=true" alone never told us:
  * fp8_gemm        Linear calls that really reached torch._scaled_mm (counted inside comfy_kitchen's
                    _fp8_scaled_mm, i.e. after its own checks, only when it returned);
  * bf16_dequant    Linear calls computed by the exact BF16 dequant path on purpose (bf16 mode);
  * bf16_fallback   calls that WANTED FP8 but ran BF16, with a reason per call:
                      sm<89, cpu_device, not_fp8_weight, layout:<name>, shape_k%16 / shape_n%16,
                      empty_input, full_precision_flag, kitchen_dequant_fallback (comfy_kitchen
                      caught an exception from _scaled_mm and dequantised);
  * an optional one-time kernel audit (--fp8-audit): torch.profiler around one FP8 Linear records
    the CUDA kernel names; names with e4m3/fp8 (cuBLASLt sm89 FP8 GEMMs) prove that the matmul ran
    as an FP8 tensor-core kernel. Nothing is inferred from the flag.

All counters are plain Python integers (no CUDA sync). LoRA (LightX2V) adapters are separate BF16
nn.Linear layers that peft adds around the FP8 base layer; they are counted as lora_bf16 only when
the audit is on (cheap module hooks are not installed otherwise).
"""
from __future__ import annotations

STATS: dict = {}
_STATE = {"mode": "bf16", "count_bytes": False, "audit": False, "audited": False, "cc": None, "log": print}


def reset() -> None:
    STATS.clear()
    STATS.update(mode=_STATE["mode"], fp8_gemm=0, bf16_dequant=0, bf16_fallback=0, dequant_bytes=0,
                 kitchen_scaled_mm=0, reasons={}, audit=None, device_cc=_STATE["cc"])


reset()


def snapshot() -> dict:
    out = dict(STATS)
    out["reasons"] = dict(STATS.get("reasons") or {})
    wanted = out.get("fp8_gemm", 0) + out.get("bf16_fallback", 0)
    out["fp8_share"] = round(out["fp8_gemm"] / wanted, 4) if wanted else None
    return out


def _fallback(reason: str) -> None:
    STATS["bf16_fallback"] += 1
    r = STATS["reasons"]
    r[reason] = r.get(reason, 0) + 1


def eligibility(module, inputs, cc=None) -> str | None:
    """None when this Linear call can run as an FP8 GEMM, else the reason it cannot (pure, CPU-testable)."""
    w = getattr(module, "weight", None)
    layout = getattr(w, "_layout_cls", None)
    if layout is None:
        return "not_fp8_weight"
    if layout != "TensorCoreFP8Layout":
        return f"layout:{layout}"
    dev = getattr(inputs, "device", None)
    if dev is None or dev.type != "cuda":
        return "cpu_device"
    cc = cc if cc is not None else _STATE["cc"]
    if cc is not None and tuple(cc) < (8, 9):
        return "sm<89"
    if int(module.in_features) % 16:
        return "shape_k%16"
    if int(module.out_features) % 16:
        return "shape_n%16"
    if inputs.numel() == 0:
        return "empty_input"
    if (getattr(w, "comfy_quant", None) or {}).get("full_precision_matrix_mult", False):
        return "full_precision_flag"
    return None


def _wrap_kitchen() -> bool:
    """Count torch._scaled_mm calls made by comfy_kitchen's FP8 linear handler."""
    try:
        import comfy_kitchen.tensor.fp8 as kfp8
    except Exception:
        return False
    if getattr(kfp8, "_nova_counted", False):
        return True
    original = kfp8._fp8_scaled_mm

    def counted(*a, **k):
        out = original(*a, **k)
        STATS["kitchen_scaled_mm"] = STATS.get("kitchen_scaled_mm", 0) + 1
        return out

    kfp8._fp8_scaled_mm = counted
    kfp8._nova_counted = True
    kfp8._nova_original_scaled_mm = original
    return True


def _audit(call, log):
    """Run `call` once under torch.profiler and classify the CUDA kernels it launched."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        out = call()
        torch.cuda.synchronize()
    names = []
    for ev in prof.key_averages():
        dev_t = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0) or 0
        if dev_t > 0 and not str(ev.key).startswith(("aten::", "cuda", "Memcpy", "Memset")):
            names.append(str(ev.key))
    joined = " ".join(names).lower()
    fp8_kernel = any(s in joined for s in ("e4m3", "fp8", "f8f8", "_f8_", "e5m2"))
    res = {"kernels": names[:8], "fp8_tensor_core_kernel": fp8_kernel}
    log(f"FP8 kernel audit: {'FP8 GEMM kernel seen' if fp8_kernel else 'NO FP8 kernel name seen'}; "
        f"kernels {names[:4]}")
    return res, out


def install(mode: str = "bf16", device=None, count_bytes: bool = False, audit: bool = False, log=print) -> str:
    """mode bf16 | fp8. Returns the effective mode (fp8 is downgraded to bf16 on GPUs below SM 8.9)."""
    import torch
    import torch.nn.functional as F
    from diffusers.quantizers.comfy.utils import ComfyLinear

    cc = None
    if torch.cuda.is_available():
        try:
            dev = torch.device(device) if device is not None else torch.device("cuda")
            cc = torch.cuda.get_device_capability(dev.index if dev.index is not None else torch.cuda.current_device())
        except Exception:
            cc = None
    effective = mode
    if mode == "fp8" and cc is not None and tuple(cc) < (8, 9):
        log(f"FP8 matmul needs compute capability 8.9+ (this GPU: {cc[0]}.{cc[1]}); using exact BF16 instead")
        effective = "bf16-fallback"
    _STATE.update(mode=effective, count_bytes=count_bytes, audit=audit and mode == "fp8", audited=False, cc=cc,
                  log=log)
    reset()
    if not hasattr(ComfyLinear, "_wan_original_forward"):
        ComfyLinear._wan_original_forward = ComfyLinear.forward
    original = ComfyLinear._wan_original_forward
    if mode == "fp8":
        _wrap_kitchen()

    def bf16_forward(self, inputs):
        weight = self.weight
        w = weight.dequantize().to(weight.dtype)
        STATS["bf16_dequant"] += 1
        if _STATE["count_bytes"]:
            STATS["dequant_bytes"] += w.numel() * w.element_size()
        return F.linear(inputs.to(weight.dtype), w, self.bias)

    def fallback_forward(self, inputs, reason):
        _fallback(reason)
        weight = self.weight
        w = weight.dequantize().to(weight.dtype)
        return F.linear(inputs.to(weight.dtype), w, self.bias)

    def fp8_forward(self, inputs):
        if _STATE["mode"] != "fp8":
            return fallback_forward(self, inputs, "sm<89")
        why = eligibility(self, inputs)
        if why is not None:
            return fallback_forward(self, inputs, why)
        # diffusers' group offloading / our streamer rebuild the weight wrapper through __tensor_unflatten__,
        # which drops the Comfy-specific attributes ComfyLinear reads. The checkpoint has none of them (plain
        # per-tensor FP8), so restoring the defaults is exact.
        weight = self.weight
        if not hasattr(weight, "pre_quant_scale"):
            weight.pre_quant_scale = None
            weight.input_scale = None
            weight.comfy_quant = {}
        before = STATS["kitchen_scaled_mm"]
        if _STATE["audit"] and not _STATE["audited"]:
            _STATE["audited"] = True
            try:
                res, out = _audit(lambda: original(self, inputs), _STATE["log"])
                STATS["audit"] = res
            except Exception as error:      # profiler unavailable: run normally, note why
                STATS["audit"] = {"error": f"{type(error).__name__}: {error}"}
                out = original(self, inputs)
        else:
            out = original(self, inputs)
        if STATS["kitchen_scaled_mm"] > before:
            STATS["fp8_gemm"] += 1
        else:
            _fallback("kitchen_dequant_fallback")
        return out

    ComfyLinear.forward = fp8_forward if mode == "fp8" else bf16_forward
    if mode == "fp8":
        log(f"FP8 matmul installed (compute capability {cc}); counters: fp8_gemm / bf16_fallback per reason"
            + ("; one-time kernel audit on" if _STATE["audit"] else ""))
    return effective


def summary_line(s: dict | None = None) -> str:
    s = s or snapshot()
    if s.get("mode", "").startswith("fp8"):
        return (f"FP8 GEMM {s['fp8_gemm']}, BF16 fallback {s['bf16_fallback']} {s['reasons'] or ''}, "
                f"share {s.get('fp8_share')}")
    return f"BF16 dequant matmuls {s.get('bf16_dequant', 0)}"


# ------------------------------------------------------------------ V19.1: activation scale without the abs copy
def fast_amax_scale(tensor, dtype):
    """Per-tensor FP8 scale identical to comfy_kitchen's `torch.amax(tensor.abs()) / finfo(dtype).max`.

    The stock expression materialises tensor.abs(): a full BF16 copy of the activation (e.g. 20280 x 13824 x 2 B
    = 560 MB for an FFN input at 832x480x49) written and read once more, before one reduction. aminmax reads the
    activation once and writes two scalars. max(|min|, |max|) == max(|x|) exactly (abs is exact), and the division
    happens in the same dtype, so the scale and therefore the FP8 activations are bit-identical."""
    import torch

    mn, mx = torch.aminmax(tensor)
    return torch.maximum(mn.abs(), mx.abs()) / torch.finfo(dtype).max


def install_fast_amax(log=print) -> bool:
    """Patch comfy_kitchen's TensorCoreFP8Layout.quantize for dynamic (scale=None/'recalculate') activation scales.
    Static scales stored in the checkpoint are untouched. Any error inside the fast path falls back to the stock
    method for that call. Returns True when installed."""
    try:
        from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout
    except Exception as error:
        log(f"FP8 fast amax not installed ({type(error).__name__}: {error})")
        return False
    if getattr(TensorCoreFP8Layout, "_nova_fast_amax", False):
        return True
    original = TensorCoreFP8Layout.quantize.__func__

    def quantize(cls, tensor, scale=None, dtype=None, **kwargs):
        import torch

        dtype = dtype or torch.float8_e4m3fn
        if (scale is None or (isinstance(scale, str) and scale == "recalculate")) and tensor.is_cuda:
            try:
                scale = fast_amax_scale(tensor, dtype)
                STATS["fast_amax"] = STATS.get("fast_amax", 0) + 1
            except Exception:
                scale = None
        return original(cls, tensor, scale=scale, dtype=dtype, **kwargs)

    TensorCoreFP8Layout.quantize = classmethod(quantize)
    TensorCoreFP8Layout._nova_fast_amax = True
    TensorCoreFP8Layout._nova_original_quantize = original
    log("FP8 activation scale: single-pass aminmax (bit-identical to amax(abs(x)), no activation-sized copy)")
    return True
