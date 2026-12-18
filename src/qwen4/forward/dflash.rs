//! Round 10: DFlash 2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2).
//!
//! The drafter is a 5-layer network conditioned on the target's hidden states
//! at layers 19, 23, 27, 31 and 35. Nova taps the input of the following block
//! (the attention-side hyper-connection mixer output of blocks 20, 24, 28, 32
//! and 36) for every committed token. A commit projects those taps to the K/V
//! rings of the drafter layers; a draft runs a block of 8 rows (the anchor
//! token and 7 mask tokens), puts rows 1..7 through the target output head,
//! keeps the top 16 tokens per row and walks the candidate selector (a
//! rank-256 predecessor x position x successor score added to the logits).
//!
//! The drafter only proposes tokens: the target verifies every draft, so
//! drafter numerics (its matrices are Q8_0 on the GPU by default) can only
//! change acceptance, never the output.

use super::{reader::Reader, WIDTH};
use crate::pool::Pool;
use std::{
    collections::HashMap,
    ffi::c_void,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    ptr,
};

/// Target layers whose outputs condition the drafter (config `target_layer_ids`).
pub const TARGET_LAYERS: [u32; 5] = [19, 23, 27, 31, 35];
/// Nova blocks whose input is that output.
pub const TAP_BLOCKS: [u32; 5] = [20, 24, 28, 32, 36];
/// Rows of a draft block: the anchor and BLOCK - 1 drafted tokens.
pub const BLOCK: usize = 8;
const MASK_TOKEN: u32 = 248_077;
const TOP_K: usize = 16;
const RANK: usize = 256;
const VOCAB: usize = 248_320;
const LAYERS: usize = 5;
const WINDOW: usize = 2048;
const CAP: usize = WINDOW + 64;
const FF: usize = 6144;
const KV: usize = 256;
const DYN: usize = 512;
const TAPS: usize = 5;
const Q8_0: u32 = 8;
const BF16: u32 = 30;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativeDFlashLayer {
    attn_kproj: *const c_void,
    attn_base: *const f32,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    o: *const c_void,
    q_norm: *const f32,
    k_norm: *const f32,
    in_norm: *const f32,
    post_norm: *const f32,
    mlp_kproj: *const c_void,
    mlp_base: *const f32,
    gate: *const c_void,
    up: *const c_void,
    down: *const c_void,
    ring_k: *mut f32,
    ring_v: *mut f32,
}

impl NativeDFlashLayer {
    const EMPTY: Self = Self {
        attn_kproj: ptr::null(),
        attn_base: ptr::null(),
        q: ptr::null(),
        k: ptr::null(),
        v: ptr::null(),
        o: ptr::null(),
        q_norm: ptr::null(),
        k_norm: ptr::null(),
        in_norm: ptr::null(),
        post_norm: ptr::null(),
        mlp_kproj: ptr::null(),
        mlp_base: ptr::null(),
        gate: ptr::null(),
        up: ptr::null(),
        down: ptr::null(),
        ring_k: ptr::null_mut(),
        ring_v: ptr::null_mut(),
    };
}

/// Mirrors `DFlashModel` in nova_cuda.cu (checked by size at load).
#[repr(C)]
pub(super) struct NativeDFlash {
    kind: u32,
    layers: u32,
    cap: usize,
    window: usize,
    eps: f32,
    theta: f32,
    fc: *const c_void,
    hidden_norm: *const f32,
    norm: *const f32,
    sel_h: *const c_void,
    layer: [NativeDFlashLayer; LAYERS],
}

/// Drafter counters for telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct DFlashCounters {
    pub drafts: u64,
    pub drafted_tokens: u64,
    pub committed_rows: u64,
    pub restarts: u64,
    pub vram_bytes: u64,
    pub draft_ms_total: f64,
    /// Parts of `draft_ms_total` (network, target head, top-k, selector) and the commits.
    pub part_ms: [f64; 5],
}

pub(super) struct DFlash {
    native: NativeDFlash,
    file: File,
    data_start: u64,
    pred_offset: u64,
    succ_offset: u64,
    /// Codebook rows read so far (predecessor and successor), as f32.
    pred_cache: HashMap<u32, Box<[f32; RANK]>>,
    succ_cache: HashMap<u32, Box<[f32; RANK]>>,
    /// Next cache index the rings expect, and the first valid one.
    next: usize,
    lo_min: usize,
    started: bool,
    mask_embedding: Vec<f32>,
    embeds: Vec<f32>,
    normed: Vec<f32>,
    selector: Vec<f32>,
    logits: Vec<f32>,
    taps: Vec<f32>,
    pub(super) counters: DFlashCounters,
    /// Softmax probability of each drafted token among its candidates.
    pub(super) confidence: Vec<f32>,
}

// SAFETY: the raw pointers are device addresses owned by the CUDA backend.
unsafe impl Send for DFlash {}

/// Minimal JSON value for the safetensors header.
enum Json {
    Str(String),
    Num(f64),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
    Other,
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while self.at < self.bytes.len() && self.bytes[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn bad() -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, "DFlash: bad safetensors header")
    }

    fn value(&mut self) -> io::Result<Json> {
        self.ws();
        match self.bytes.get(self.at).copied().ok_or_else(Self::bad)? {
            b'{' => {
                self.at += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.bytes.get(self.at) == Some(&b'}') {
                        self.at += 1;
                        return Ok(Json::Obj(items));
                    }
                    let Json::Str(key) = self.value()? else { return Err(Self::bad()) };
                    self.ws();
                    if self.bytes.get(self.at) != Some(&b':') {
                        return Err(Self::bad());
                    }
                    self.at += 1;
                    let value = self.value()?;
                    items.push((key, value));
                    self.ws();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {}
                        _ => return Err(Self::bad()),
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.bytes.get(self.at) == Some(&b']') {
                        self.at += 1;
                        return Ok(Json::Arr(items));
                    }
                    items.push(self.value()?);
                    self.ws();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {}
                        _ => return Err(Self::bad()),
                    }
                }
            }
            b'"' => {
                self.at += 1;
                let mut out = String::new();
                while let Some(&c) = self.bytes.get(self.at) {
                    self.at += 1;
                    match c {
                        b'"' => return Ok(Json::Str(out)),
                        b'\\' => {
                            let e = *self.bytes.get(self.at).ok_or_else(Self::bad)?;
                            self.at += 1;
                            out.push(match e {
                                b'n' => '\n',
                                b't' => '\t',
                                other => other as char,
                            });
                        }
                        other => out.push(other as char),
                    }
                }
                Err(Self::bad())
            }
            b'-' | b'0'..=b'9' => {
                let begin = self.at;
                while self.at < self.bytes.len()
                    && matches!(self.bytes[self.at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.bytes[begin..self.at]).map_err(|_| Self::bad())?;
                text.parse::<f64>().map(Json::Num).map_err(|_| Self::bad())
            }
            _ => {
                // true / false / null
                while self.at < self.bytes.len() && self.bytes[self.at].is_ascii_alphabetic() {
                    self.at += 1;
                }
                Ok(Json::Other)
            }
        }
    }
}

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    begin: u64,
    end: u64,
}

fn read_header(file: &mut File) -> io::Result<(u64, HashMap<String, Entry>)> {
    let mut size = [0u8; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    if size > 64 << 20 {
        return Err(JsonParser::bad());
    }
    let mut header = vec![0u8; size as usize];
    file.read_exact(&mut header)?;
    let Json::Obj(items) = (JsonParser { bytes: &header, at: 0 }).value()? else {
        return Err(JsonParser::bad());
    };
    let mut entries = HashMap::new();
    for (name, value) in items {
        let Json::Obj(fields) = value else { continue };
        let mut entry = Entry { dtype: String::new(), shape: Vec::new(), begin: 0, end: 0 };
        for (key, field) in fields {
            match (key.as_str(), field) {
                ("dtype", Json::Str(dtype)) => entry.dtype = dtype,
                ("shape", Json::Arr(dims)) => {
                    entry.shape = dims
                        .iter()
                        .map(|d| if let Json::Num(n) = d { *n as usize } else { 0 })
                        .collect();
                }
                ("data_offsets", Json::Arr(offsets)) if offsets.len() == 2 => {
                    if let (Json::Num(a), Json::Num(b)) = (&offsets[0], &offsets[1]) {
                        entry.begin = *a as u64;
                        entry.end = *b as u64;
                    }
                }
                _ => {}
            }
        }
        entries.insert(name, entry);
    }
    Ok((8 + size, entries))
}

fn bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect()
}

/// IEEE half from f32, round to nearest even (finite inputs).
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut out = m >> shift;
        let rest = m & ((1 << shift) - 1);
        if rest > half || (rest == half && out & 1 == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let mut out = ((e as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && out & 1 == 1) {
        out += 1;
    }
    sign | out as u16
}

fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let mant = f32::from(bits & 0x3ff);
    if exp == 0 {
        sign * mant * 2f32.powi(-24)
    } else {
        sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// GGML Q8_0 rows (34-byte blocks of 32 columns) from f32 rows.
fn quantize_q8(values: &[f32], columns: usize) -> Vec<u8> {
    let blocks = values.len() / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    debug_assert!(columns % 32 == 0);
    for block in values.chunks_exact(32) {
        let amax = block.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = amax / 127.0;
        let bits = f16_bits(d);
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&bits.to_le_bytes());
        for &x in block {
            out.push((x * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    let _ = f16_value;
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Default checkpoint location (NOVA_DFLASH_MODEL overrides).
pub fn default_path() -> PathBuf {
    std::env::var_os("NOVA_DFLASH_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            // NOVA_MODELS_DIR (set by the launchers from nova.config.json), else .\models
            std::env::var_os("NOVA_MODELS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("models"))
                .join("Qwen4-35B-A3B-Dflash2")
                .join("model.safetensors")
        })
}

/// Resolve a directory or file path to the safetensors file.
pub fn checkpoint_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    }
}

impl DFlash {
    /// Load the checkpoint onto the GPU. `Ok(None)` (nothing kept) when
    /// there is no CUDA backend or not enough VRAM.
    #[cfg(feature = "cuda")]
    pub(super) fn load(rd: &mut Reader<'_>, path: &Path) -> io::Result<Option<Self>> {
        let path = checkpoint_file(path);
        let mut file = File::open(&path)?;
        let (data_start, entries) = read_header(&mut file)?;
        let get = |name: &str| -> io::Result<&Entry> {
            entries.get(name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("DFlash: tensor {name} missing"))
            })
        };
        // Shape checks against the drafter this code implements.
        let expect = |name: &str, shape: &[usize]| -> io::Result<()> {
            let entry = get(name)?;
            if entry.dtype != "BF16" || entry.shape != shape || entry.end - entry.begin != 2 * shape.iter().product::<usize>() as u64 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("DFlash: tensor {name} has an unexpected layout")));
            }
            Ok(())
        };
        expect("fc.weight", &[WIDTH, TAPS * WIDTH])?;
        expect("candidate_selector.predecessor_codebook", &[VOCAB, RANK])?;
        expect("candidate_selector.successor_codebook", &[VOCAB, RANK])?;
        expect("candidate_selector.hidden_projection.weight", &[RANK, WIDTH])?;
        let quantize = std::env::var("NOVA_DFLASH_Q8").map_or(true, |v| v != "0");
        let kind = if quantize { Q8_0 } else { BF16 };
        let Some(backend) = rd.backend() else { return Ok(None) };
        if !backend.dflash_layout_ok() {
            return Err(io::Error::other("DFlash: native model layout mismatch"));
        }
        let read = |file: &mut File, name: &str| -> io::Result<Vec<u8>> {
            let entry = get(name)?;
            let mut bytes = vec![0u8; (entry.end - entry.begin) as usize];
            file.seek(SeekFrom::Start(data_start + entry.begin))?;
            file.read_exact(&mut bytes)?;
            Ok(bytes)
        };
        let mut failed = false;
        let mut matrix = |backend: &mut super::cuda::Backend, file: &mut File, name: &str, rows: usize, columns: usize| -> io::Result<*const c_void> {
            expect(name, &[rows, columns])?;
            let raw = read(file, name)?;
            let bytes = if quantize { quantize_q8(&bf16(&raw), columns) } else { raw };
            match backend.dflash_upload(&bytes)? {
                Some(ptr) => Ok(ptr.cast_const()),
                None => {
                    failed = true;
                    Ok(ptr::null())
                }
            }
        };
        let mut native = NativeDFlash {
            kind,
            layers: LAYERS as u32,
            cap: CAP,
            window: WINDOW,
            eps: 1e-6,
            theta: 1e7,
            fc: ptr::null(),
            hidden_norm: ptr::null(),
            norm: ptr::null(),
            sel_h: ptr::null(),
            layer: [NativeDFlashLayer::EMPTY; LAYERS],
        };
        native.fc = matrix(backend, &mut file, "fc.weight", WIDTH, TAPS * WIDTH)?;
        native.sel_h = matrix(backend, &mut file, "candidate_selector.hidden_projection.weight", RANK, WIDTH)?;
        for l in 0..LAYERS {
            let p = |s: &str| format!("layers.{l}.{s}");
            let layer = &mut native.layer[l];
            layer.attn_kproj = matrix(backend, &mut file, &p("attention_conv.kernel_projection.weight"), DYN, WIDTH)?;
            layer.q = matrix(backend, &mut file, &p("self_attn.q_proj.weight"), WIDTH, WIDTH)?;
            layer.k = matrix(backend, &mut file, &p("self_attn.k_proj.weight"), KV, WIDTH)?;
            layer.v = matrix(backend, &mut file, &p("self_attn.v_proj.weight"), KV, WIDTH)?;
            layer.o = matrix(backend, &mut file, &p("self_attn.o_proj.weight"), WIDTH, WIDTH)?;
            layer.mlp_kproj = matrix(backend, &mut file, &p("mlp_conv.kernel_projection.weight"), DYN, WIDTH)?;
            layer.gate = matrix(backend, &mut file, &p("mlp.gate_proj.weight"), FF, WIDTH)?;
            layer.up = matrix(backend, &mut file, &p("mlp.up_proj.weight"), FF, WIDTH)?;
            layer.down = matrix(backend, &mut file, &p("mlp.down_proj.weight"), WIDTH, FF)?;
        }
        drop(matrix);
        let mut vector = |backend: &mut super::cuda::Backend, file: &mut File, name: &str, shape: &[usize]| -> io::Result<*const f32> {
            expect(name, shape)?;
            let values = bf16(&read(file, name)?);
            match backend.dflash_upload(&f32_bytes(&values))? {
                Some(ptr) => Ok(ptr.cast_const().cast()),
                None => {
                    failed = true;
                    Ok(ptr::null())
                }
            }
        };
        native.hidden_norm = vector(backend, &mut file, "hidden_norm.weight", &[WIDTH])?;
        native.norm = vector(backend, &mut file, "norm.weight", &[WIDTH])?;
        for l in 0..LAYERS {
            let p = |s: &str| format!("layers.{l}.{s}");
            let layer = &mut native.layer[l];
            layer.attn_base = vector(backend, &mut file, &p("attention_conv.base_kernel"), &[2, 2, WIDTH])?;
            layer.mlp_base = vector(backend, &mut file, &p("mlp_conv.base_kernel"), &[2, 2, WIDTH])?;
            layer.q_norm = vector(backend, &mut file, &p("self_attn.q_norm.weight"), &[128])?;
            layer.k_norm = vector(backend, &mut file, &p("self_attn.k_norm.weight"), &[128])?;
            layer.in_norm = vector(backend, &mut file, &p("input_layernorm.weight"), &[WIDTH])?;
            layer.post_norm = vector(backend, &mut file, &p("post_attention_layernorm.weight"), &[WIDTH])?;
        }
        drop(vector);
        for l in 0..LAYERS {
            let ring = CAP * KV * 4;
            let k = backend.dflash_zeroed(ring)?;
            let v = backend.dflash_zeroed(ring)?;
            match (k, v) {
                (Some(k), Some(v)) => {
                    native.layer[l].ring_k = k.cast();
                    native.layer[l].ring_v = v.cast();
                }
                _ => failed = true,
            }
        }
        if failed {
            backend.dflash_free();
            return Ok(None);
        }
        let vram = backend.dflash_bytes() as u64;
        let pred = get("candidate_selector.predecessor_codebook")?.begin;
        let succ = get("candidate_selector.successor_codebook")?.begin;
        let mut mask_embedding = vec![0.0; WIDTH];
        rd.embedding("token_embd.weight", u64::from(MASK_TOKEN), &mut mask_embedding)?;
        Ok(Some(Self {
            native,
            file,
            data_start,
            pred_offset: pred,
            succ_offset: succ,
            pred_cache: HashMap::new(),
            succ_cache: HashMap::new(),
            next: 0,
            lo_min: 0,
            started: false,
            mask_embedding,
            embeds: vec![0.0; BLOCK * WIDTH],
            normed: vec![0.0; (BLOCK - 1) * WIDTH],
            selector: vec![0.0; (BLOCK - 1) * RANK],
            logits: Vec::new(),
            taps: Vec::new(),
            counters: DFlashCounters { vram_bytes: vram, ..DFlashCounters::default() },
            confidence: Vec::with_capacity(BLOCK),
        }))
    }

    /// A new sequence: the rings hold nothing valid any more.
    pub(super) fn reset(&mut self) {
        self.started = false;
        self.next = 0;
        self.lo_min = 0;
    }

    /// The next cache index the drafter has context up to (exclusive).
    pub(super) fn next(&self) -> usize {
        if self.started { self.next } else { usize::MAX }
    }

    pub(super) fn taps_buffer(&mut self) -> &mut Vec<f32> {
        &mut self.taps
    }

    /// Commit tap rows of `count` tokens starting at cache index `first`
    /// (from `self.taps`). A gap restarts the context there.
    #[cfg(feature = "cuda")]
    pub(super) fn commit(&mut self, rd: &mut Reader<'_>, first: usize, count: usize) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let begun = std::time::Instant::now();
        if !self.started || first != self.next {
            if self.started {
                self.counters.restarts += 1;
            }
            self.started = true;
            self.lo_min = first;
        }
        // Only the last WINDOW rows can still be attended to.
        let skip = count.saturating_sub(WINDOW);
        let per = TAPS * WIDTH;
        let Some(backend) = rd.backend() else {
            return Err(io::Error::other("DFlash: CUDA backend lost"));
        };
        backend.dflash_commit(&self.native, &self.taps[skip * per..count * per], count - skip, first + skip)?;
        if skip > 0 {
            self.lo_min = self.lo_min.max(first + skip);
        }
        self.next = first + count;
        self.counters.committed_rows += count as u64;
        self.counters.part_ms[4] += begun.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn row(&mut self, successor: bool, token: u32) -> io::Result<[f32; RANK]> {
        let cache = if successor { &mut self.succ_cache } else { &mut self.pred_cache };
        if let Some(row) = cache.get(&token) {
            return Ok(**row);
        }
        if cache.len() >= 65_536 {
            cache.clear();
        }
        let base = if successor { self.succ_offset } else { self.pred_offset };
        let mut bytes = [0u8; RANK * 2];
        self.file.seek(SeekFrom::Start(self.data_start + base + u64::from(token) * (RANK as u64 * 2)))?;
        self.file.read_exact(&mut bytes)?;
        let mut row = [0.0f32; RANK];
        for (value, b) in row.iter_mut().zip(bytes.chunks_exact(2)) {
            *value = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
        }
        let cache = if successor { &mut self.succ_cache } else { &mut self.pred_cache };
        cache.insert(token, Box::new(row));
        Ok(row)
    }

    /// Draft up to `want` (1..=7) tokens after `anchor`, which sits at cache
    /// index `pos0` (the context must reach `pos0`). Greedy: each position
    /// takes the best of its top-16 head tokens under the selector score.
    #[cfg(feature = "cuda")]
    pub(super) fn draft(
        &mut self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        anchor: u32,
        pos0: usize,
        want: usize,
        out: &mut Vec<u32>,
    ) -> io::Result<usize> {
        out.clear();
        self.confidence.clear();
        if !self.started || self.next != pos0 || want == 0 {
            return Ok(0);
        }
        let started = std::time::Instant::now();
        let rows = (want + 1).min(BLOCK);
        let drafts = rows - 1;
        rd.embedding("token_embd.weight", u64::from(anchor), &mut self.embeds[..WIDTH])?;
        for row in 1..rows {
            self.embeds[row * WIDTH..(row + 1) * WIDTH].copy_from_slice(&self.mask_embedding);
        }
        {
            let Some(backend) = rd.backend() else {
                return Err(io::Error::other("DFlash: CUDA backend lost"));
            };
            backend.dflash_draft(
                &self.native,
                &self.embeds,
                rows,
                pos0,
                self.lo_min,
                &mut self.normed,
                &mut self.selector,
            )?;
        }
        let net = started.elapsed().as_secs_f64() * 1e3;
        // Target head over the drafted rows.
        self.logits.resize(drafts * VOCAB, 0.0);
        let normed = &self.normed[..drafts * WIDTH];
        if !rd.output_lanes(normed, drafts, &mut self.logits)? {
            for row in 0..drafts {
                rd.output(pool, &normed[row * WIDTH..(row + 1) * WIDTH], &mut self.logits[row * VOCAB..(row + 1) * VOCAB])?;
            }
        }
        let head = started.elapsed().as_secs_f64() * 1e3;
        // Top-16 per row, in parallel.
        let mut tops = vec![[(0u32, f32::NEG_INFINITY); TOP_K]; drafts];
        {
            let logits = &self.logits;
            let tops_ptr = crate::pool::SyncPtr(tops.as_mut_ptr());
            pool.run(drafts, &|row, _| {
                let values = &logits[row * VOCAB..(row + 1) * VOCAB];
                let mut best = [(0u32, f32::NEG_INFINITY); TOP_K];
                for (token, &value) in values.iter().enumerate() {
                    if value > best[TOP_K - 1].1 {
                        let mut at = TOP_K - 1;
                        while at > 0 && best[at - 1].1 < value {
                            best[at] = best[at - 1];
                            at -= 1;
                        }
                        best[at] = (token as u32, value);
                    }
                }
                // SAFETY: each task writes its own row.
                unsafe { *tops_ptr.get().add(row) = best };
            });
        }
        let ranked = started.elapsed().as_secs_f64() * 1e3;
        // Candidate path with the selector score.
        let mut prev = anchor;
        for (p, top) in tops.iter().enumerate() {
            let h: [f32; RANK] = self.selector[p * RANK..(p + 1) * RANK].try_into().expect("rank");
            let pred = self.row(false, prev)?;
            let mut ph = [0.0f32; RANK];
            for r in 0..RANK {
                ph[r] = pred[r] * h[r];
            }
            let mut best = (top[0].0, f32::NEG_INFINITY);
            let mut scores = [f32::NEG_INFINITY; TOP_K];
            for (slot, &(token, logit)) in top.iter().enumerate() {
                if !logit.is_finite() {
                    continue;
                }
                let succ = self.row(true, token)?;
                let bonus: f32 = ph.iter().zip(succ.iter()).map(|(a, b)| a * b).sum();
                let score = logit + bonus;
                scores[slot] = score;
                if score > best.1 {
                    best = (token, score);
                }
            }
            let total: f32 = scores.iter().map(|s| (s - best.1).exp()).sum();
            self.confidence.push(if total.is_finite() && total > 0.0 { 1.0 / total } else { 0.0 });
            out.push(best.0);
            prev = best.0;
        }
        let done = started.elapsed().as_secs_f64() * 1e3;
        for (part, ms) in self.counters.part_ms.iter_mut().zip([net, head - net, ranked - head, done - ranked]) {
            *part += ms;
        }
        self.counters.drafts += 1;
        self.counters.drafted_tokens += out.len() as u64;
        self.counters.draft_ms_total += started.elapsed().as_secs_f64() * 1e3;
        Ok(out.len())
    }
}
