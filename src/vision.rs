//! Nova's eyes: the Qwen3-VL vision encoder that Qwen4-35B-A3B ships as
//! `mmproj-*.gguf` (projector type `qwen3vl_merger`), on the CPU.
//!
//! A picture (or two video frames) of `w x h` pixels, both multiples of 32,
//! becomes `(w/32) * (h/32)` rows of the language model width (2048):
//! 16x16 patches -> patch embedding (conv over 2 frames) + learned position
//! table (bilinear, align corners) -> 27 ViT blocks (LayerNorm, attention with
//! 2D RoPE over all patches, tanh-GELU MLP) -> LayerNorm -> each 2x2 patch
//! group concatenated (4608) -> Linear, GELU, Linear -> 2048.
//! The maths follows Hugging Face `Qwen3VLVisionModel` and llama.cpp
//! `tools/mtmd/models/qwen3vl.cpp`.

use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

const PATCH: usize = 16;
const MERGE: usize = 2;
/// Pixels per side of one output token.
pub const FACTOR: usize = PATCH * MERGE;

enum Data {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

struct Tensor {
    dims: Vec<usize>,
    data: Data,
}

impl Tensor {
    fn f32(&self) -> io::Result<&[f32]> {
        match &self.data {
            Data::F32(v) => Ok(v),
            Data::Bf16(_) => Err(bad("expected an F32 tensor")),
        }
    }
}

/// Weights of a linear layer: `out` rows of `inp` values.
struct Linear<'a> {
    weight: &'a Data,
    bias: &'a [f32],
    inp: usize,
    out: usize,
}

pub struct Vision {
    tensors: HashMap<String, Tensor>,
    width: usize,
    heads: usize,
    ffn: usize,
    blocks: usize,
    eps: f32,
    pos_side: usize,
    /// Language model width of each output row.
    pub out_width: usize,
    threads: usize,
}

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("vision: {what}"))
}

// ------------------------------------------------------------------ loading

struct Header<R: Read> {
    r: R,
}

impl<R: Read> Header<R> {
    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        if n > 1 << 20 {
            return Err(bad("string too long"));
        }
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|_| bad("bad string"))
    }
    /// Reads one metadata value; numbers come back as f64, others as None.
    fn value(&mut self, tag: u32) -> io::Result<Option<f64>> {
        Ok(match tag {
            0 | 1 | 7 => {
                let mut b = [0u8; 1];
                self.r.read_exact(&mut b)?;
                Some(b[0] as f64)
            }
            2 | 3 => {
                let mut b = [0u8; 2];
                self.r.read_exact(&mut b)?;
                Some(u16::from_le_bytes(b) as f64)
            }
            4 => Some(self.u32()? as f64),
            5 => Some(self.u32()? as i32 as f64),
            6 => Some(f32::from_bits(self.u32()?) as f64),
            10 => Some(self.u64()? as f64),
            11 => Some(self.u64()? as i64 as f64),
            12 => Some(f64::from_bits(self.u64()?)),
            8 => {
                self.string()?;
                None
            }
            9 => {
                let inner = self.u32()?;
                let count = self.u64()? as usize;
                for _ in 0..count {
                    self.value(inner)?;
                }
                None
            }
            _ => return Err(bad("unknown metadata type")),
        })
    }
}

impl Vision {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = File::open(path.as_ref())?;
        let mut h = Header { r: BufReader::new(file.try_clone()?) };
        let mut magic = [0u8; 4];
        h.r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let version = h.u32()?;
        if version < 2 {
            return Err(bad("old GGUF version"));
        }
        let tensor_count = h.u64()? as usize;
        let meta_count = h.u64()? as usize;
        let mut meta = HashMap::new();
        let mut projector = String::new();
        for _ in 0..meta_count {
            let key = h.string()?;
            let tag = h.u32()?;
            if key == "clip.projector_type" && tag == 8 {
                projector = h.string()?;
                continue;
            }
            if let Some(v) = h.value(tag)? {
                meta.insert(key, v);
            }
        }
        if projector != "qwen3vl_merger" {
            return Err(bad(&format!("projector type {projector:?} is not qwen3vl_merger")));
        }
        let mut infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = h.string()?;
            let n = h.u32()? as usize;
            let dims: Vec<usize> = (0..n).map(|_| h.u64().map(|d| d as usize)).collect::<io::Result<_>>()?;
            let kind = h.u32()?;
            let offset = h.u64()?;
            infos.push((name, dims, kind, offset));
        }
        let alignment = meta.get("general.alignment").map_or(32, |&v| v as u64);
        let header_end = {
            // BufReader position = bytes consumed from the file.
            let consumed = h.r.stream_position()?;
            consumed.div_ceil(alignment) * alignment
        };
        let mut tensors = HashMap::new();
        for (name, dims, kind, offset) in infos {
            let count: usize = dims.iter().product();
            file.seek(SeekFrom::Start(header_end + offset))?;
            let data = match kind {
                0 => {
                    let mut bytes = vec![0u8; count * 4];
                    file.read_exact(&mut bytes)?;
                    Data::F32(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
                }
                30 => {
                    let mut bytes = vec![0u8; count * 2];
                    file.read_exact(&mut bytes)?;
                    Data::Bf16(bytes.chunks_exact(2).map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect())
                }
                1 => {
                    let mut bytes = vec![0u8; count * 2];
                    file.read_exact(&mut bytes)?;
                    Data::F32(bytes.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes(b.try_into().unwrap()))).collect())
                }
                other => return Err(bad(&format!("tensor {name} has unsupported type {other}"))),
            };
            tensors.insert(name, Tensor { dims, data });
        }
        let get = |key: &str| meta.get(key).copied().ok_or_else(|| bad(&format!("missing {key}")));
        let width = get("clip.vision.embedding_length")? as usize;
        let heads = get("clip.vision.attention.head_count")? as usize;
        let ffn = get("clip.vision.feed_forward_length")? as usize;
        let blocks = get("clip.vision.block_count")? as usize;
        let eps = meta.get("clip.vision.attention.layer_norm_epsilon").copied().unwrap_or(1e-6) as f32;
        let patch = get("clip.vision.patch_size")? as usize;
        if patch != PATCH || meta.get("clip.vision.spatial_merge_size").map_or(2, |&v| v as usize) != MERGE {
            return Err(bad("unexpected patch or merge size"));
        }
        let pos = tensors.get("v.position_embd.weight").ok_or_else(|| bad("missing position table"))?;
        let pos_side = (pos.dims[1] as f64).sqrt() as usize;
        if pos_side * pos_side != pos.dims[1] || pos.dims[0] != width {
            return Err(bad("position table is not square"));
        }
        let out_width = tensors.get("mm.2.bias").ok_or_else(|| bad("missing mm.2.bias"))?.dims[0];
        if width % heads != 0 || (width / heads) % 4 != 0 {
            return Err(bad("head width"));
        }
        if (0..blocks).any(|b| tensors.contains_key(&format!("v.deepstack.{b}.fc1.weight"))) {
            return Err(bad("deepstack layers are not supported"));
        }
        let threads = std::env::var("NOVA_VISION_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()));
        Ok(Self { tensors, width, heads, ffn, blocks, eps, pos_side, out_width, threads })
    }

    fn tensor(&self, name: &str) -> io::Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| bad(&format!("missing tensor {name}")))
    }

    fn linear(&self, weight: &str, bias: &str) -> io::Result<Linear<'_>> {
        let w = self.tensor(weight)?;
        let b = self.tensor(bias)?.f32()?;
        if w.dims.len() != 2 || w.dims[1] != b.len() {
            return Err(bad(&format!("{weight} shape")));
        }
        Ok(Linear { weight: &w.data, bias: b, inp: w.dims[0], out: w.dims[1] })
    }

    /// Encode one picture. `frames` holds 1 or 2 RGB images of `w x h` bytes
    /// each (two = consecutive video frames). Returns (rows, nx, ny) with
    /// `nx * ny` rows of `out_width` floats in row-major grid order.
    pub fn encode(&self, frames: &[&[u8]], w: usize, h: usize) -> io::Result<(Vec<f32>, usize, usize)> {
        if frames.is_empty() || frames.len() > 2 {
            return Err(bad("give 1 or 2 frames"));
        }
        if w == 0 || h == 0 || w % FACTOR != 0 || h % FACTOR != 0 {
            return Err(bad("size must be a multiple of 32"));
        }
        if frames.iter().any(|f| f.len() != w * h * 3) {
            return Err(bad("frame byte count"));
        }
        let (gw, gh) = (w / PATCH, h / PATCH);
        let n = gw * gh;
        let d = self.width;
        // Patch order: 2x2 merge groups in row-major order, each group row-major.
        let order: Vec<(usize, usize)> = (0..gh / 2)
            .flat_map(|by| (0..gw / 2).map(move |bx| (by, bx)))
            .flat_map(|(by, bx)| (0..4).map(move |k| (2 * by + k / 2, 2 * bx + k % 2)))
            .collect();

        // Patch embedding: one conv kernel per frame; a still picture is both frames.
        let w0 = self.tensor("v.patch_embd.weight")?.f32()?;
        let w1 = self.tensor("v.patch_embd.weight.1")?.f32()?;
        let pin = 3 * PATCH * PATCH;
        if w0.len() != d * pin || w1.len() != d * pin {
            return Err(bad("patch kernel shape"));
        }
        let second = frames.get(1).copied().unwrap_or(frames[0]);
        let mut pixels = vec![0.0f32; n * 2 * pin];
        for (i, &(row, col)) in order.iter().enumerate() {
            for (f, frame) in [frames[0], second].into_iter().enumerate() {
                let dst = &mut pixels[(i * 2 + f) * pin..(i * 2 + f + 1) * pin];
                for c in 0..3 {
                    for ky in 0..PATCH {
                        for kx in 0..PATCH {
                            let (y, x) = (row * PATCH + ky, col * PATCH + kx);
                            let v = frame[(y * w + x) * 3 + c] as f32 / 255.0;
                            dst[(c * PATCH + ky) * PATCH + kx] = (v - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
        let mut kernel = vec![0.0f32; d * 2 * pin];
        for o in 0..d {
            kernel[o * 2 * pin..o * 2 * pin + pin].copy_from_slice(&w0[o * pin..(o + 1) * pin]);
            kernel[o * 2 * pin + pin..(o + 1) * 2 * pin].copy_from_slice(&w1[o * pin..(o + 1) * pin]);
        }
        let patch_bias = self.tensor("v.patch_embd.bias")?.f32()?;
        let mut x = vec![0.0f32; n * d];
        self.gemm(&pixels, n, &Data::F32(kernel), 2 * pin, d, Some(patch_bias), &mut x);

        // Learned positions, bilinear with aligned corners, in patch order.
        let table = self.tensor("v.position_embd.weight")?.f32()?;
        let side = self.pos_side;
        let coord = |i: usize, count: usize| -> (usize, usize, f32) {
            let s = if count > 1 { i as f32 * (side - 1) as f32 / (count - 1) as f32 } else { 0.0 };
            let lo = s.floor() as usize;
            let hi = (lo + 1).min(side - 1);
            (lo, hi, s - lo as f32)
        };
        for (i, &(row, col)) in order.iter().enumerate() {
            let (y0, y1, fy) = coord(row, gh);
            let (x0, x1, fx) = coord(col, gw);
            let corners = [
                (y0, x0, (1.0 - fy) * (1.0 - fx)),
                (y0, x1, (1.0 - fy) * fx),
                (y1, x0, fy * (1.0 - fx)),
                (y1, x1, fy * fx),
            ];
            let dst = &mut x[i * d..(i + 1) * d];
            for (y, xx, weight) in corners {
                let src = &table[(y * side + xx) * d..(y * side + xx + 1) * d];
                for (a, &b) in dst.iter_mut().zip(src) {
                    *a += weight * b;
                }
            }
        }

        // 2D RoPE tables per patch: pair j < hw/4 uses the row, the rest the column.
        let hw = d / self.heads;
        let half = hw / 2;
        let quarter = half / 2;
        let mut cos = vec![0.0f32; n * half];
        let mut sin = vec![0.0f32; n * half];
        for (i, &(row, col)) in order.iter().enumerate() {
            for j in 0..half {
                let (pos, k) = if j < quarter { (row, j) } else { (col, j - quarter) };
                let inv = 10000f64.powf(-2.0 * k as f64 / half as f64);
                let angle = pos as f64 * inv;
                cos[i * half + j] = angle.cos() as f32;
                sin[i * half + j] = angle.sin() as f32;
            }
        }

        let mut normed = vec![0.0f32; n * d];
        let mut qkv = vec![0.0f32; n * 3 * d];
        let mut attended = vec![0.0f32; n * d];
        let mut branch = vec![0.0f32; n * d];
        let mut hidden = vec![0.0f32; n * self.ffn];
        for b in 0..self.blocks {
            let t = |s: &str| format!("v.blk.{b}.{s}");
            self.layer_norm(&x, &t("ln1.weight"), &t("ln1.bias"), &mut normed)?;
            let l = self.linear(&t("attn_qkv.weight"), &t("attn_qkv.bias"))?;
            self.gemm(&normed, n, l.weight, l.inp, l.out, Some(l.bias), &mut qkv);
            self.attention(&mut qkv, n, &cos, &sin, &mut attended);
            let l = self.linear(&t("attn_out.weight"), &t("attn_out.bias"))?;
            self.gemm(&attended, n, l.weight, l.inp, l.out, Some(l.bias), &mut branch);
            add(&mut x, &branch);
            self.layer_norm(&x, &t("ln2.weight"), &t("ln2.bias"), &mut normed)?;
            let l = self.linear(&t("ffn_up.weight"), &t("ffn_up.bias"))?;
            self.gemm(&normed, n, l.weight, l.inp, l.out, Some(l.bias), &mut hidden);
            self.parallel_map(&mut hidden, gelu_tanh);
            let l = self.linear(&t("ffn_down.weight"), &t("ffn_down.bias"))?;
            self.gemm(&hidden, n, l.weight, l.inp, l.out, Some(l.bias), &mut branch);
            add(&mut x, &branch);
        }
        self.layer_norm(&x, "v.post_ln.weight", "v.post_ln.bias", &mut normed)?;
        // Each 2x2 group is 4 consecutive patches: rows of 4 * width.
        let tokens = n / 4;
        let l = self.linear("mm.0.weight", "mm.0.bias")?;
        if l.inp != 4 * d {
            return Err(bad("merger width"));
        }
        let mut merged = vec![0.0f32; tokens * l.out];
        self.gemm(&normed, tokens, l.weight, l.inp, l.out, Some(l.bias), &mut merged);
        self.parallel_map(&mut merged, gelu_erf);
        let l2 = self.linear("mm.2.weight", "mm.2.bias")?;
        let mut out = vec![0.0f32; tokens * l2.out];
        self.gemm(&merged, tokens, l2.weight, l2.inp, l2.out, Some(l2.bias), &mut out);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(bad("non-finite output"));
        }
        Ok((out, gw / 2, gh / 2))
    }

    fn layer_norm(&self, x: &[f32], weight: &str, bias: &str, out: &mut [f32]) -> io::Result<()> {
        let g = self.tensor(weight)?.f32()?;
        let b = self.tensor(bias)?.f32()?;
        let d = self.width;
        let eps = self.eps;
        for (src, dst) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            let mean = src.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = src.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();
            for i in 0..d {
                dst[i] = ((src[i] as f64 - mean) * inv) as f32 * g[i] + b[i];
            }
        }
        Ok(())
    }

    fn parallel_map(&self, values: &mut [f32], f: fn(f32) -> f32) {
        let chunk = values.len().div_ceil(self.threads).max(1);
        std::thread::scope(|s| {
            for part in values.chunks_mut(chunk) {
                s.spawn(move || part.iter_mut().for_each(|v| *v = f(*v)));
            }
        });
    }

    /// Full attention over all patches. `qkv` rows are [q | k | v], each
    /// `heads x head_width`. RoPE is applied to q and k in place.
    fn attention(&self, qkv: &mut [f32], n: usize, cos: &[f32], sin: &[f32], out: &mut [f32]) {
        let d = self.width;
        let heads = self.heads;
        let hw = d / heads;
        let half = hw / 2;
        for (i, row) in qkv.chunks_exact_mut(3 * d).enumerate() {
            let (c, s) = (&cos[i * half..(i + 1) * half], &sin[i * half..(i + 1) * half]);
            for head in row[..2 * d].chunks_exact_mut(hw) {
                let (a, b) = head.split_at_mut(half);
                for j in 0..half {
                    let (x, y) = (a[j], b[j]);
                    a[j] = x * c[j] - y * s[j];
                    b[j] = y * c[j] + x * s[j];
                }
            }
        }
        // Per head: contiguous Q, K and transposed V.
        let mut q = vec![0.0f32; heads * n * hw];
        let mut k = vec![0.0f32; heads * n * hw];
        let mut vt = vec![0.0f32; heads * hw * n];
        for (i, row) in qkv.chunks_exact(3 * d).enumerate() {
            for h in 0..heads {
                q[(h * n + i) * hw..(h * n + i + 1) * hw].copy_from_slice(&row[h * hw..(h + 1) * hw]);
                k[(h * n + i) * hw..(h * n + i + 1) * hw].copy_from_slice(&row[d + h * hw..d + (h + 1) * hw]);
                for j in 0..hw {
                    vt[(h * hw + j) * n + i] = row[2 * d + h * hw + j];
                }
            }
        }
        let scale = 1.0 / (hw as f32).sqrt();
        const QB: usize = 32;
        let blocks = n.div_ceil(QB);
        let next = AtomicUsize::new(0);
        let out_ptr = SyncPtr(out.as_mut_ptr());
        std::thread::scope(|s| {
            for _ in 0..self.threads {
                s.spawn(|| {
                    let mut scores = vec![0.0f32; QB * n];
                    let mut part = vec![0.0f32; QB * hw];
                    loop {
                        let task = next.fetch_add(1, Ordering::Relaxed);
                        if task >= heads * blocks {
                            break;
                        }
                        let (h, qb) = (task / blocks, task % blocks);
                        let rows = QB.min(n - qb * QB);
                        let qs = &q[(h * n + qb * QB) * hw..(h * n + qb * QB + rows) * hw];
                        let ks = &k[h * n * hw..(h + 1) * n * hw];
                        gemm_tile(qs, rows, ks, hw, n, &mut scores[..rows * n]);
                        for r in 0..rows {
                            let srow = &mut scores[r * n..(r + 1) * n];
                            let mut max = f32::NEG_INFINITY;
                            for v in srow.iter_mut() {
                                *v *= scale;
                                max = max.max(*v);
                            }
                            let mut sum = 0.0f32;
                            for v in srow.iter_mut() {
                                *v = (*v - max).exp();
                                sum += *v;
                            }
                            let inv = 1.0 / sum;
                            for v in srow.iter_mut() {
                                *v *= inv;
                            }
                        }
                        let vs = &vt[h * hw * n..(h + 1) * hw * n];
                        gemm_tile(&scores[..rows * n], rows, vs, n, hw, &mut part[..rows * hw]);
                        for r in 0..rows {
                            let i = qb * QB + r;
                            // SAFETY: each (head, query block) writes its own slice.
                            unsafe {
                                let dst = out_ptr.get().add(i * d + h * hw);
                                std::ptr::copy_nonoverlapping(part[r * hw..].as_ptr(), dst, hw);
                            }
                        }
                    }
                });
            }
        });
    }

    /// `out[n x o] = x[n x i] * W^T + bias`, W = `o` rows of `i` values.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, x: &[f32], n: usize, weight: &Data, i: usize, o: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        const OB: usize = 32;
        const NB: usize = 256;
        let oblocks = o.div_ceil(OB);
        let nblocks = n.div_ceil(NB);
        let next = AtomicUsize::new(0);
        let out_ptr = SyncPtr(out.as_mut_ptr());
        std::thread::scope(|s| {
            for _ in 0..self.threads.min(oblocks * nblocks) {
                s.spawn(|| {
                    let mut wf = vec![0.0f32; OB * i];
                    let mut tile = vec![0.0f32; NB * OB];
                    let mut loaded = usize::MAX;
                    loop {
                        let task = next.fetch_add(1, Ordering::Relaxed);
                        if task >= oblocks * nblocks {
                            break;
                        }
                        // Order tasks so one thread keeps its weight block across row blocks.
                        let (ob, nb) = (task / nblocks, task % nblocks);
                        let o0 = ob * OB;
                        let orows = OB.min(o - o0);
                        let ws: &[f32] = match weight {
                            Data::F32(v) => &v[o0 * i..(o0 + orows) * i],
                            Data::Bf16(v) => {
                                if loaded != ob {
                                    for (dst, &src) in wf[..orows * i].iter_mut().zip(&v[o0 * i..(o0 + orows) * i]) {
                                        *dst = f32::from_bits((src as u32) << 16);
                                    }
                                    loaded = ob;
                                }
                                &wf[..orows * i]
                            }
                        };
                        let n0 = nb * NB;
                        let nrows = NB.min(n - n0);
                        gemm_tile(&x[n0 * i..(n0 + nrows) * i], nrows, ws, i, orows, &mut tile[..nrows * orows]);
                        for r in 0..nrows {
                            for c in 0..orows {
                                let v = tile[r * orows + c] + bias.map_or(0.0, |b| b[o0 + c]);
                                // SAFETY: each task writes its own (row block, column block).
                                unsafe { *out_ptr.get().add((n0 + r) * o + o0 + c) = v };
                            }
                        }
                    }
                });
            }
        });
    }
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + (C * (x + 0.044_715 * x * x * x)).tanh())
}

fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2) as f32)
}

/// erf with ~1e-7 relative error (Abramowitz-Stegun 7.1.26 is too coarse; use
/// the complementary series from Numerical Recipes `erfc` Chebyshev fit).
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98 + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
        .exp();
    if x >= 0.0 { 1.0 - r } else { r - 1.0 }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// `out[r x c] = a[r x k] * b[c x k]^T` (both row-major over k).
fn gemm_tile(a: &[f32], rows: usize, b: &[f32], k: usize, cols: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU supports AVX2 and FMA (checked above).
        unsafe { gemm_tile_avx2(a, rows, b, k, cols, out) };
        return;
    }
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = dot(&a[r * k..(r + 1) * k], &b[c * k..(c + 1) * k]);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for i in 0..chunks {
        for l in 0..8 {
            acc[l] += a[i * 8 + l] * b[i * 8 + l];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tile_avx2(a: &[f32], rows: usize, b: &[f32], k: usize, cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
    let k8 = k / 8 * 8;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut r = 0;
    while r < rows {
        let rn = (rows - r).min(4);
        let mut c = 0;
        while c < cols {
            let cn = (cols - c).min(4);
            let mut acc = [[_mm256_setzero_ps(); 4]; 4];
            let mut kk = 0;
            if rn == 4 && cn == 4 {
                while kk < k8 {
                    let a0 = _mm256_loadu_ps(ap.add(r * k + kk));
                    let a1 = _mm256_loadu_ps(ap.add((r + 1) * k + kk));
                    let a2 = _mm256_loadu_ps(ap.add((r + 2) * k + kk));
                    let a3 = _mm256_loadu_ps(ap.add((r + 3) * k + kk));
                    for (j, accj) in acc.iter_mut().enumerate() {
                        let bv = _mm256_loadu_ps(bp.add((c + j) * k + kk));
                        accj[0] = _mm256_fmadd_ps(a0, bv, accj[0]);
                        accj[1] = _mm256_fmadd_ps(a1, bv, accj[1]);
                        accj[2] = _mm256_fmadd_ps(a2, bv, accj[2]);
                        accj[3] = _mm256_fmadd_ps(a3, bv, accj[3]);
                    }
                    kk += 8;
                }
            } else {
                while kk < k8 {
                    for j in 0..cn {
                        let bv = _mm256_loadu_ps(bp.add((c + j) * k + kk));
                        for i in 0..rn {
                            let av = _mm256_loadu_ps(ap.add((r + i) * k + kk));
                            acc[j][i] = _mm256_fmadd_ps(av, bv, acc[j][i]);
                        }
                    }
                    kk += 8;
                }
            }
            for j in 0..cn {
                for i in 0..rn {
                    let mut sum = hsum(acc[j][i]);
                    for t in k8..k {
                        sum += *ap.add((r + i) * k + t) * *bp.add((c + j) * k + t);
                    }
                    out[(r + i) * cols + c + j] = sum;
                }
            }
            c += 4;
        }
        r += 4;
    }
}

/// Qwen-VL `smart_resize`: the size a picture is scaled to before encoding,
/// both sides multiples of 32, total tokens between `min_tokens` and `max_tokens`.
pub fn smart_resize(width: usize, height: usize, min_tokens: usize, max_tokens: usize) -> (usize, usize) {
    let f = FACTOR as f64;
    let (w, h) = (width as f64, height as f64);
    let round = |v: f64| (v / f).round_ties_even() * f;
    let (mut wb, mut hb) = (round(w).max(f), round(h).max(f));
    let max_pixels = (max_tokens * FACTOR * FACTOR) as f64;
    let min_pixels = (min_tokens * FACTOR * FACTOR) as f64;
    if wb * hb > max_pixels {
        let beta = (w * h / max_pixels).sqrt();
        wb = ((w / beta / f).floor() * f).max(f);
        hb = ((h / beta / f).floor() * f).max(f);
    } else if wb * hb < min_pixels {
        let beta = (min_pixels / (w * h)).sqrt();
        wb = (w * beta / f).ceil() * f;
        hb = (h * beta / f).ceil() * f;
    }
    (wb as usize, hb as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_tile_matches_scalar() {
        let (rows, k, cols) = (7, 21, 6);
        let a: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..cols * k).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut out = vec![0.0; rows * cols];
        gemm_tile(&a, rows, &b, k, cols, &mut out);
        for r in 0..rows {
            for c in 0..cols {
                let want: f32 = (0..k).map(|t| a[r * k + t] * b[c * k + t]).sum();
                assert!((out[r * cols + c] - want).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn erf_is_accurate() {
        for &(x, want) in &[(0.5, 0.520_499_877_8), (1.0, 0.842_700_792_9), (-2.0, -0.995_322_265)] {
            assert!((erf(x) - want).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn smart_resize_keeps_multiples() {
        assert_eq!(smart_resize(1366, 768, 8, 1024), (1344, 736));
        let (w, h) = smart_resize(100, 50, 8, 1024);
        assert!(w % 32 == 0 && h % 32 == 0 && (w / 32) * (h / 32) >= 8);
    }
}
