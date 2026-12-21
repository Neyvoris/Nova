"""Round V3: custom double-buffered weight streaming for the Wan experts (and umT5).

What diffusers' block-level group offloading does today (diffusers @ 3a37ebf, with
use_stream=True, non_blocking=True, num_blocks_per_group=1, low_cpu_mem_usage=True):
  * prefetches block N+1 on a side stream while block N computes  (real overlap), but
  * record_stream=False, so every block offload calls current_stream().synchronize():
    the CPU waits for the GPU at the end of every block;
  * the next block's pageable->pinned staging memcpy then runs on the main thread *after*
    that synchronisation and before the following kernels are enqueued -> a GPU bubble of
    (memcpy of ~0.36 GB) per block, 160 blocks per 4-step video;
  * device memory for every block is freshly allocated and freed (allocator churn).

This streamer:
  * keeps K persistent device "arenas" (one flat uint8 buffer per slot, sized for the largest
    block); weights are bound as views, so there is no allocation churn and no record_stream
    hazard (arenas are never freed while in use);
  * a loader thread does pageable -> pinned staging memcpy (two pinned staging buffers) and
    enqueues ONE H2D copy per block on a dedicated copy stream;
  * dependencies use CUDA events only: compute waits on "ready[slot]" (GPU-side wait), the copy
    into a slot waits on "done[slot]" recorded after the previous block in that slot finished.
    The main thread never synchronises the device;
  * optional resident blocks stay on the GPU for the whole run (--resident-blocks);
  * prefetch distance = slots - 1, cyclic (block 0 of the next step is prefetched after the last
    block), out-of-order requests (caches that skip blocks) are loaded on demand.

CPU copies are the tensors loaded from the checkpoint (never copied back from the GPU).
Disabled by default (--weight-stream diffusers); enable with --weight-stream custom.

Round V12 (adaptive GPU residency):
  * resident blocks are initialised through the two persistent pinned staging buffers (the pinned
    memory pool) instead of one fresh pinned allocation per block;
  * set_resident(k) changes the number of resident blocks at a safe point (between diffusion steps):
    promotion copies the blocks once and they are never streamed again (saves k x 0.356 GiB of H2D
    and of host staging memcpy per step); demotion frees their arenas after a device sync;
  * the loader splits its time into staging_copy_ms (pageable -> pinned memcpy, CPU) and
    staging_wait_ms (waiting until a staging buffer's previous H2D finished), so a loader-bound
    stream can be told apart from a compute-bound one;
  * slots >= 3 is triple buffering (prefetch distance = slots - 1).
Residency is exact: the same weight bytes are used, only where they live changes.
"""
from __future__ import annotations

import queue
import threading
import time

ALIGN = 256


def _is_wrapper(t) -> bool:
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass

    return is_traceable_wrapper_subclass(t)


def _leaves(t):
    """Plain inner tensors of a (possibly nested) wrapper subclass, depth-first, plus rebuild info."""
    if not _is_wrapper(t):
        return [t], None
    names, ctx = t.__tensor_flatten__()
    leaves, spec = [], []
    for n in names:
        inner = getattr(t, n)
        sub_leaves, sub_spec = _leaves(inner)
        spec.append((n, len(sub_leaves), sub_spec, inner))
        leaves.extend(sub_leaves)
    return leaves, (type(t), ctx, tuple(t.shape), tuple(t.stride()), spec)


def _rebuild(spec, leaves):
    cls, ctx, shape, stride, parts = spec
    inner, i = {}, 0
    for name, count, sub_spec, _ in parts:
        chunk = leaves[i:i + count]
        i += count
        inner[name] = chunk[0] if sub_spec is None else _rebuild(sub_spec, chunk)
    return cls.__tensor_unflatten__(inner, ctx, shape, stride)


class _Entry:
    __slots__ = ("module", "name", "is_param", "spec", "cpu", "offsets", "nbytes")


class _Layout:
    def __init__(self, module):
        import torch

        self.entries = []
        off = 0
        for mod in module.modules():
            for is_param, store in ((True, mod._parameters), (False, mod._buffers)):
                for name, t in list(store.items()):
                    if t is None:
                        continue
                    leaves, spec = _leaves(t)
                    e = _Entry()
                    e.module, e.name, e.is_param, e.spec = mod, name, is_param, spec
                    e.cpu, e.offsets, e.nbytes = [], [], []
                    for leaf in leaves:
                        # detach(): a new tensor on the same CPU storage. Keeping the Parameter object itself
                        # would follow later `param.data = gpu_view` rebinds and copy stale GPU data back.
                        leaf = leaf.detach()
                        if leaf.device.type != "cpu":
                            leaf = leaf.cpu()
                        if not leaf.is_contiguous():
                            leaf = leaf.contiguous()
                        e.cpu.append(leaf)
                        n = leaf.numel() * leaf.element_size()
                        e.offsets.append(off)
                        e.nbytes.append(n)
                        off += -(-n // ALIGN) * ALIGN
                    self.entries.append(e)
        self.total = off
        self.dtype_check = torch.uint8

    def bind(self, arena) -> None:
        """Point the module's tensors at views of `arena` (GPU) or back at the CPU originals."""
        import torch

        for e in self.entries:
            if arena is None:
                views = e.cpu
            else:
                views = [arena[o:o + n].view(c.dtype).view(c.shape) for c, o, n in zip(e.cpu, e.offsets, e.nbytes)]
            store = e.module._parameters if e.is_param else e.module._buffers
            cur = store[e.name]
            if e.spec is None:
                if e.is_param:
                    cur.data = views[0]
                else:
                    store[e.name] = views[0]
            else:
                new = _rebuild(e.spec, views)
                if e.is_param:
                    torch.utils.swap_tensors(cur, new)
                else:
                    store[e.name] = new

    def copy_to_staging(self, staging) -> None:
        for e in self.entries:
            for c, o, n in zip(e.cpu, e.offsets, e.nbytes):
                staging[o:o + n].copy_(c.reshape(-1).view(staging.dtype) if c.dtype != staging.dtype
                                       else c.reshape(-1))


def move_module_tensors(module, device, recurse_skip=()) -> None:
    """Move parameters/buffers of `module` (except children named in recurse_skip) to `device`,
    rebuilding wrapper subclasses (FP8 ComfyQuantizedTensor) through their inner tensors."""
    import torch

    def visit(mod, prefix):
        for is_param, store in ((True, mod._parameters), (False, mod._buffers)):
            for name, t in list(store.items()):
                if t is None or t.device == torch.device(device):
                    continue
                leaves, spec = _leaves(t)
                moved = [leaf.to(device) for leaf in leaves]
                if spec is None:
                    if is_param:
                        t.data = moved[0]
                    else:
                        store[name] = moved[0]
                else:
                    new = _rebuild(spec, moved)
                    if is_param:
                        torch.utils.swap_tensors(t, new)
                    else:
                        store[name] = new
        for cname, child in mod._modules.items():
            if child is None or (prefix + cname) in recurse_skip:
                continue
            visit(child, prefix + cname + ".")

    visit(module, "")


class BlockStreamer:
    def __init__(self, blocks, device, slots: int = 2, resident: int = 0, telemetry=None, log=print,
                 pin_staging: bool = True):
        import torch

        if slots < 2:
            raise ValueError("--stream-slots must be >= 2 (double buffering)")
        self.torch = torch
        self.blocks = list(blocks)
        self.n = len(self.blocks)
        self.device = torch.device(device)
        self.slots = slots
        self.resident = max(0, min(resident, self.n - 1))
        self.tel = telemetry
        self.log = log
        self.layouts = [_Layout(b) for b in self.blocks]
        self.block_bytes = max(lay.total for lay in self.layouts)
        self.arenas = [torch.empty(self.block_bytes, dtype=torch.uint8, device=self.device) for _ in range(slots)]
        self.res_arenas = {}
        self.slot_block = [None] * slots          # which block occupies each slot
        self.block_slot = {}                      # block -> slot (streamed blocks)
        self.ready = [None] * slots               # event: copy into slot finished
        self.done = [None] * slots                # event: last compute reading slot finished
        self.busy = [False] * slots               # slot used by the block currently computing
        self.ran = [True] * slots                 # occupant has run since it was loaded (evictable)
        self.pending = {}                         # block -> threading.Event (H2D enqueued)
        self.copy_stream = torch.cuda.Stream(self.device)
        self.staging = []
        self.pinned = False
        if pin_staging:
            try:
                self.staging = [torch.empty(self.block_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
                self.pinned = True
            except RuntimeError as error:
                self.log(f"Streamer: pinned staging unavailable ({error}); copying from pageable memory")
        self.staging_ev = [None, None]
        self.error = None
        self.staging_next = 0
        self.q = queue.Queue()
        self.stop = False
        self.loader = threading.Thread(target=self._loader, name="wan-weight-loader", daemon=True)
        self.loader.start()
        self.h2d_bytes = 0
        self.h2d_blocks = 0
        self.copy_ms = 0.0
        self.wait_ms = 0.0
        self.handles = []
        self.resident_changes = []
        for i in range(self.resident):
            arena = torch.empty(self.layouts[i].total, dtype=torch.uint8, device=self.device)
            self._copy_sync(i, arena)
            self.layouts[i].bind(arena)
            self.res_arenas[i] = arena
        for i, b in enumerate(self.blocks):
            self.handles.append(b.register_forward_pre_hook(self._make_pre(i)))
            self.handles.append(b.register_forward_hook(self._make_post(i)))
        self.log(f"Streamer: {self.n} blocks, {self.block_bytes / 2**30:.3f} GiB per block, {slots} slots, "
                 f"{self.resident} resident, pinned staging {self.pinned}")
        self._request(self._next_streamed(self.resident - 1 if self.resident else -1))

    # ------------------------------------------------------------- loading
    def _copy_sync(self, i, arena):
        """Synchronous one-off copy (resident blocks). Reuses pinned staging buffer 0 (pinned pool)."""
        lay = self.layouts[i]
        if self.pinned and self.staging:
            if self.staging_ev[0] is not None:
                self.staging_ev[0].synchronize()
            buf = self.staging[0]
        else:
            buf = self.torch.empty(lay.total, dtype=self.torch.uint8)
        lay.copy_to_staging(buf)
        arena[:lay.total].copy_(buf[:lay.total], non_blocking=False)
        self.h2d_bytes += lay.total

    def _loader(self):
        torch = self.torch
        with torch.inference_mode():          # arenas/staging may be inference tensors (low expert loads mid-run)
            while True:
                item = self.q.get()
                if item is None:
                    return
                try:
                    self._load_one(*item)
                except BaseException as error:  # never leave the compute thread waiting forever
                    self.error = error
                    item[3].set()

    def _load_one(self, block, slot, after, signal):
        torch = self.torch
        if True:
            lay = self.layouts[block]
            t0 = time.perf_counter()
            with torch.cuda.stream(self.copy_stream):
                if after is not None:
                    self.copy_stream.wait_event(after)
                if self.pinned:
                    k = self.staging_next
                    self.staging_next ^= 1
                    tw = time.perf_counter()
                    if self.staging_ev[k] is not None:
                        self.staging_ev[k].synchronize()      # loader thread only: staging k is free again
                    tc = time.perf_counter()
                    self.wait_ms += (tc - tw) * 1000
                    lay.copy_to_staging(self.staging[k])
                    self.copy_ms += (time.perf_counter() - tc) * 1000
                    self.arenas[slot][:lay.total].copy_(self.staging[k][:lay.total], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
                    self.staging_ev[k] = ev
                else:
                    for e in lay.entries:
                        for c, o, n in zip(e.cpu, e.offsets, e.nbytes):
                            self.arenas[slot][o:o + n].copy_(c.reshape(-1).view(torch.uint8), non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.copy_stream)
            self.ready[slot] = ev
            self.h2d_bytes += lay.total
            self.h2d_blocks += 1
            if self.tel is not None:
                self.tel.count("h2d_bytes", lay.total)
                self.tel.count("h2d_host_ms", (time.perf_counter() - t0) * 1000)
            signal.set()

    def _next_streamed(self, i):
        j = (i + 1) % self.n
        while j < self.resident:
            j = (j + 1) % self.n
        return j

    def _free_slot(self):
        for s in range(self.slots):
            if self.slot_block[s] is None:
                return s
        # evict only a slot that is not computing and whose occupant already ran (never a prefetch)
        for s in range(self.slots):
            if not self.busy[s] and self.ran[s]:
                return s
        return None

    def _request(self, block):
        if block < self.resident or block in self.block_slot or block in self.pending:
            return
        s = self._free_slot()
        if s is None:
            return
        old = self.slot_block[s]
        if old is not None:
            self.block_slot.pop(old, None)
        self.slot_block[s] = block
        self.block_slot[block] = s
        self.ran[s] = False
        signal = threading.Event()
        self.pending[block] = signal
        self.q.put((block, s, self.done[s], signal))

    # ------------------------------------------------------------- hooks
    def _make_pre(self, i):
        def pre(module, args):
            if i < self.resident:
                for j in range(1, self.slots):
                    self._request(self._next_streamed(i + j - 1))
                return None
            if i not in self.block_slot:
                self._request(i)
                if i not in self.block_slot:      # every slot busy: should not happen with slots >= 2
                    raise RuntimeError("weight streamer has no free slot")
            s = self.block_slot[i]
            sig = self.pending.pop(i, None)
            if sig is not None:
                if not sig.wait(timeout=600):       # H2D enqueued (not finished): ready[s] is recorded
                    raise RuntimeError(f"weight streamer: block {i} was not enqueued within 600 s")
            if self.error is not None:
                raise RuntimeError(f"weight streamer loader failed: {self.error!r}") from self.error
            self.torch.cuda.current_stream().wait_event(self.ready[s])
            self.busy[s] = True
            self.layouts[i].bind(self.arenas[s])
            nxt = i
            for _ in range(self.slots - 1):
                nxt = self._next_streamed(nxt)
                self._request(nxt)
            return None
        return pre

    def _make_post(self, i):
        def post(module, args, out):
            if i < self.resident:
                return None
            s = self.block_slot.get(i)
            if s is None:
                return None
            ev = self.torch.cuda.Event()
            ev.record()
            self.done[s] = ev
            self.busy[s] = False
            self.ran[s] = True
            nxt = i
            for _ in range(self.slots - 1):
                nxt = self._next_streamed(nxt)
                self._request(nxt)
            return None
        return post

    # ------------------------------------------------------------- V19.5: restart after an aborted forward
    def reset_after_abort(self) -> None:
        """A forward pass died between a block's pre and post hook (CUDA OOM): forget slot ownership so that the
        next pass starts at block 0. CPU weights are the originals, so nothing has to be restored."""
        for sig in list(self.pending.values()):
            sig.wait(timeout=600)
        if self.error is not None:
            raise RuntimeError(f"weight streamer loader failed: {self.error!r}") from self.error
        self.torch.cuda.synchronize(self.device)
        self.pending.clear()
        self.block_slot.clear()
        self.slot_block = [None] * self.slots
        self.ready = [None] * self.slots
        self.done = [None] * self.slots
        self.busy = [False] * self.slots
        self.ran = [True] * self.slots
        self._request(self._next_streamed(self.resident - 1 if self.resident else -1))

    # ------------------------------------------------------------- Round V12: residency at safe points
    def _drain(self):
        """Wait until every enqueued H2D copy has been enqueued and finished (safe point only)."""
        for blk, sig in list(self.pending.items()):
            sig.wait(timeout=600)
        if self.error is not None:
            raise RuntimeError(f"weight streamer loader failed: {self.error!r}") from self.error
        self.copy_stream.synchronize()

    def set_resident(self, k: int, reason: str = "") -> int:
        """Change the resident block count to k (0 .. n-1). Call ONLY between diffusion steps (no block
        is computing). Returns the new count. Promotion: blocks [old, k) are copied once into their own
        arenas. Demotion: blocks [k, old) are unbound (back to CPU) and their arenas freed after a sync."""
        torch = self.torch
        k = max(0, min(int(k), self.n - 1))
        old = self.resident
        if k == old:
            return old
        self._drain()
        torch.cuda.current_stream().synchronize()
        if k > old:
            for i in range(old, k):
                try:
                    arena = torch.empty(self.layouts[i].total, dtype=torch.uint8, device=self.device)
                except RuntimeError:                    # OOM under the hard cap: keep what was promoted so far
                    self.resident = i
                    self.resident_changes.append({"from": old, "to": i, "reason": "allocation failed"})
                    self._request(self._next_streamed(self.resident - 1 if self.resident else -1))
                    raise
                s = self.block_slot.pop(i, None)
                if s is not None:                       # a prefetched copy of a block that becomes resident
                    self.slot_block[s] = None
                    self.ran[s] = True
                    self.busy[s] = False
                self.pending.pop(i, None)
                self._copy_sync(i, arena)
                self.layouts[i].bind(arena)
                self.res_arenas[i] = arena
        else:
            for i in range(k, old):
                self.layouts[i].bind(None)
                self.res_arenas.pop(i, None)
            torch.cuda.empty_cache()
        self.resident = k
        self.resident_changes.append({"from": old, "to": k, "reason": reason})
        self.log(f"Streamer: resident blocks {old} -> {k}" + (f" ({reason})" if reason else ""))
        self._request(self._next_streamed(self.resident - 1 if self.resident else -1))
        return k

    def stats(self) -> dict:
        return {"blocks": self.n, "block_gib": round(self.block_bytes / 2**30, 4), "slots": self.slots,
                "resident": self.resident, "pinned_staging": self.pinned, "h2d_gib": round(self.h2d_bytes / 2**30, 2),
                "h2d_blocks": self.h2d_blocks, "staging_copy_ms": round(self.copy_ms, 1),
                "staging_wait_ms": round(self.wait_ms, 1), "resident_changes": list(self.resident_changes)}

    def close(self):
        for h in self.handles:
            h.remove()
        self.q.put(None)
        self.loader.join(timeout=10)
        if self.loader.is_alive():
            raise RuntimeError("Weight streaming thread did not stop; retained buffers for safety")
        self.torch.cuda.synchronize()
        for lay in self.layouts:
            lay.bind(None)
        self.arenas = []
        self.res_arenas = {}
        self.staging = []
        # Layout entries own references to CPU weights. Release them only
        # after the loader has stopped and GPU work is synchronized.
        self.layouts.clear()
        self.blocks = []
        self.pending.clear()
