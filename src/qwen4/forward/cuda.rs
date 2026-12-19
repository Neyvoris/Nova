use crate::gguf::{FileRange, ModelFile, Tensor};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{c_char, c_int, c_void, CStr},
    io,
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
};

use super::{
    attention::{HEAD_WIDTH, KV_WIDTH, PARALLEL_ROWS, QUERY_HEADS, SELECTION_LIMIT},
    dflash::NativeDFlash,
    reader::{direct_read, CHUNK_BYTES},
};

const MIB: usize = 1024 * 1024;

/// Prompt VRAM lending: routed experts are dropped from VRAM while a prompt's
/// tile scratch needs the room, and given back after it (Round 9:
/// NOVA_VRAM_LENDING=1, or the Round 8 name NOVA_RELEASE_PREFILL_VRAM).
fn vram_lending() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var_os("NOVA_RELEASE_PREFILL_VRAM").is_some()
            || std::env::var("NOVA_VRAM_LENDING").is_ok_and(|v| v == "1")
    })
}
const MAX_PINNED_BYTES: usize = 3072 * MIB;
const MIN_DENSE_BYTES: usize = MIB / 2;
const ROUTED_UPLOAD_BYTES_PER_TOKEN: usize = 96 * MIB;
const ROUTED_REUSE_WINDOW: u64 = 16;
const ROUTED_EVICT_MIN_AGE: u64 = ROUTED_REUSE_WINDOW;
/// Free VRAM kept on top of the prompt scratch before a prompt starts.
const PREFILL_MARGIN: usize = 384 * MIB;
/// Prompt scratch that does not grow with the tile: expert ring (~306 MiB) plus slack.
const PREFILL_FIXED: usize = 448 * MIB;
/// Attention-tile KV upload per context row (2 x 512 floats, 25% growth headroom).
const PREFILL_PER_ROW: usize = 5 * 1024;
/// Lower bound for the per-token scratch estimate (batch tile alone is ~140 KiB).
const MIN_PER_TOKEN: usize = 256 * 1024;
pub(super) const MAX_EXPERT_BATCH: usize = 16;
/// Round 9 small-batch verify limits (match nova_cuda.cu).
pub(super) const MAX_LANES: usize = 8;
const MAX_LANE_BATCH: usize = 80;
const NO_CAPACITY: c_int = -1;
const MAX_MANY: usize = 8;
const F32: u32 = 0;
const BF16: u32 = 30;
const Q8_0: u32 = 8;

fn rows_of(request: &Projection<'_>) -> io::Result<usize> {
    let columns = *request.tensor.dims.first().unwrap_or(&0) as usize;
    let stride = match request.tensor.kind {
        Q8_0 if columns % 32 == 0 => columns / 32 * 34,
        BF16 => columns * 2,
        F32 => columns * 4,
        _ => 0,
    };
    if stride == 0 || request.range.len() % stride != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "fused projection layout"));
    }
    Ok(request.range.len() / stride)
}

/// One expert of a routed prompt tile: host matrices and its run of uses.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ExpertTileGroup {
    pub(super) gate: *const u8,
    pub(super) up: *const u8,
    pub(super) down: *const u8,
    pub(super) first: u32,
    pub(super) count: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct NativeMany {
    weights: *const c_void,
    bytes: usize,
    kind: u32,
    rows: usize,
}

impl NativeMany {
    const EMPTY: Self = Self {
        weights: ptr::null(),
        bytes: 0,
        kind: 0,
        rows: 0,
    };
}

/// CUDA device selection and memory limits for the optional hybrid forward.
#[derive(Clone, Copy, Debug)]
pub struct CudaOptions {
    pub device: i32,
    pub weight_budget_bytes: usize,
    pub reserve_bytes: usize,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            weight_budget_bytes: 5120 * MIB,
            reserve_bytes: 1024 * MIB,
        }
    }
}

/// Session counters for successful CUDA work and resident weights.
#[derive(Clone, Copy, Debug)]
pub struct CudaStats {
    pub weight_budget_bytes: usize,
    pub resident_weight_bytes: usize,
    pub matvecs: u64,
    pub routed_hits: u64,
    pub routed_promotions: u64,
    pub attention_gpu_calls: u64,
    pub attention_fallbacks: u64,
    pub attention_workspace_bytes: usize,
    /// Routed (expert) matrices resident in VRAM.
    pub routed_matrices: usize,
    /// Experts with all three matrices resident (usable by the GPU).
    pub complete_experts: usize,
    /// Resident routed matrices whose expert is not complete (dead VRAM).
    pub incomplete_matrices: usize,
    /// Routed buffers held for reuse (allocated, not holding an expert).
    pub spare_buffers: usize,
    /// Whole experts evicted to make room.
    pub evicted_experts: u64,
    /// Victim uploads that left an expert partly resident (old path only).
    pub partial_uploads: u64,
    /// VRAM reserved by slab chunks, and the part handed out as weights.
    pub slab_reserved_bytes: usize,
    pub slab_used_bytes: usize,
    /// VRAM fallback (r10.5): fixed-weight uploads refused during a prompt
    /// that were retried after freeing VRAM, and how many of those then fit.
    pub prefill_rescues: u64,
    pub prefill_rescued: u64,
    /// Round 13: allocations refused at the VRAM reserve (engine total).
    pub vram_refusals: u64,
    /// Prompt scratch given back to the driver by the fallback.
    pub prefill_scratch_releases: u64,
    /// Allocations that fit only after lowering the reserve to its floor.
    pub prefill_floor_allocations: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WeightClass {
    Output,
    Dense,
    Routed,
}

#[derive(Clone, Copy)]
pub(super) struct Projection<'a> {
    pub tensor: &'a Tensor,
    pub start: u64,
    pub range: FileRange,
    pub class: WeightClass,
}

pub(super) struct Backend {
    weights: BTreeMap<FileRange, Resident>,
    context: Context,
    limits: [usize; 3],
    resident: [usize; 3],
    last_seen: BTreeMap<FileRange, u64>,
    routed_lru: BTreeSet<(u64, FileRange)>,
    token: u64,
    routed_upload_left: usize,
    accepting_weights: bool,
    /// Consecutive checks that found room again after a refused allocation.
    room_checks: u8,
    /// Round 13: allocations the driver refused at the VRAM reserve, and how
    /// many of them were logged (1, 2, 4, 8 ... then every 64th): the cache
    /// filling up to the reserve is normal and used to flood the log.
    vram_refusals: u64,
    reserve_bytes: usize,
    matvecs: u64,
    routed_hits: u64,
    routed_promotions: u64,
    pending: Option<Pending>,
    /// Victim uploads queued on the promote stream (NOVA_ASYNC_VICTIM), with
    /// the token they were made in. Counted in `resident`, entered into
    /// `weights` by `finish_uploads`.
    in_flight: Vec<(FileRange, Allocation, u64)>,
    async_victim: bool,
    /// NOVA_GPU_GROUP_CACHE (default on): routed VRAM is managed per expert
    /// (gate+up+down as one entry, evicted together, reserved before upload).
    group_cache: bool,
    /// Round 8 hot placement (NOVA_GPU_HOT): the caller picks which experts
    /// live in VRAM by decayed use frequency, so uploads never fall back to
    /// LRU eviction (`evict_lru_expert` refuses; see `evict_expert`).
    pub(super) hot_placement: bool,
    /// The three ranges of the expert each routed matrix belongs to.
    groups: BTreeMap<FileRange, [FileRange; 3]>,
    /// Sub-allocator for weights that would waste a 2 MiB driver page.
    slabs: Arc<Mutex<SlabPool>>,
    slabs_on: bool,
    /// Routed buffers freed by expert eviction, reused before new
    /// allocations. Counted in `resident[Routed]`.
    spare: Vec<Allocation>,
    evicted_experts: u64,
    partial_uploads: u64,
    /// Recurrent state of GPU DeltaNet blocks, by block index.
    states: BTreeMap<u32, Allocation>,
    attention_requested: bool,
    attention: Option<AttentionWorkspace>,
    attention_tile_blocked: bool,
    attention_gpu_calls: u64,
    attention_fallbacks: u64,
    /// A prompt ran since the last decode step; its tile scratch is still held.
    prefill_open: bool,
    /// Largest VRAM the prompt scratch was seen to hold (freed after prompts).
    prefill_need: usize,
    /// Scratch bytes per tile token beyond the fixed part, largest seen.
    prefill_per_token: usize,
    /// Tile tokens and KV rows of the prompt in progress.
    prefill_shape: (usize, usize),
    /// Round 9 speculative verify: per DeltaNet block, device copies of the
    /// recurrent state after each verified lane (allocated on first use).
    snapshots: BTreeMap<u32, Vec<Allocation>>,
    /// Round 9: VRAM for snapshots could not be allocated; verify is refused.
    snapshots_failed: bool,
    /// Round 9: snapshot buffers reserved at start (before expert uploads
    /// fill VRAM), handed out by `ensure_snapshots`.
    snapshot_pool: Vec<Allocation>,
    journals: BTreeMap<u32, Allocation>,
    /// Round 10 DFlash 2 drafter weights and K/V rings.
    dflash: Vec<Allocation>,
    /// VRAM fallback (r10.5, NOVA_PREFILL_FALLBACK=0 disables): a fixed weight
    /// refused during a prompt is retried after routed experts and the
    /// prompt scratch went back to the driver.
    fallback: bool,
    /// Rescues left in the current prompt (so a prompt that has fallen back
    /// to the CPU does not try again for every matrix).
    rescues_left: u32,
    /// Reserve floor (NOVA_PREFILL_RESERVE_FLOOR_MIB, default 512) and
    /// whether the current tile may allocate down to it.
    floor_bytes: usize,
    floor_on: bool,
    /// An expert stage upload is live (its buffer must not be released).
    stage_live: bool,
    prefill_rescues: u64,
    prefill_rescued: u64,
    prefill_scratch_releases: u64,
    prefill_floor_allocations: u64,
}

/// Rescues allowed per prompt before refusals are final again.
const RESCUES_PER_PROMPT: u32 = 8;

/// VRAM fallback switch (NOVA_PREFILL_FALLBACK=0 turns it off).
pub(super) fn prefill_fallback_enabled() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("NOVA_PREFILL_FALLBACK").map_or(true, |v| v != "0"))
}

/// r10.5 test hook: NOVA_TEST_WEIGHT_REFUSALS=N refuses the first N fixed
/// weight uploads made during prompts, as if the driver had no room.
fn test_refusal() -> bool {
    use std::sync::atomic::{AtomicI64, Ordering};
    static LEFT: AtomicI64 = AtomicI64::new(i64::MIN);
    if LEFT.load(Ordering::Relaxed) == i64::MIN {
        let n = std::env::var("NOVA_TEST_WEIGHT_REFUSALS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0);
        let _ = LEFT.compare_exchange(i64::MIN, n, Ordering::Relaxed, Ordering::Relaxed);
    }
    LEFT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n > 0).then(|| n - 1))
        .is_ok()
}

/// Reserve floor for the last GPU rung, never above the reserve itself.
fn floor_bytes(reserve: usize) -> usize {
    std::env::var("NOVA_PREFILL_RESERVE_FLOOR_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(512 * MIB, |mib| mib * MIB)
        .min(reserve)
}

struct AttentionWorkspace {
    device: Allocation,
    packed: Vec<f32>,
    /// Round 14 (NOVA_PIN_ATTENTION=1, experimental, default off): the packed
    /// K/V rows are page-locked once, so the per-token upload of up to
    /// 2 x 2051 x 512 floats (8.4 MB per attention layer) is a direct DMA
    /// instead of a copy through the driver's staging buffer. Same bytes,
    /// same kernel: only the copy path changes. GPU UNTESTED.
    pinned: bool,
    pin_tried: bool,
}

impl Drop for AttentionWorkspace {
    fn drop(&mut self) {
        if self.pinned {
            // Page-locked memory must not go back to the allocator while
            // registered; the context may already be gone, so keep it (once
            // per CUDA backend, ~8.4 MB) until the process ends.
            std::mem::forget(std::mem::take(&mut self.packed));
        }
    }
}

fn pin_attention_requested() -> bool {
    std::env::var("NOVA_PIN_ATTENTION").is_ok_and(|value| value == "1")
}

impl AttentionWorkspace {
    fn run(
        &mut self,
        context: &mut Context,
        keys: &[f32],
        values: &[f32],
        selection: &[usize],
        query_gate: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        let rows = selection.len();
        if !(1..=SELECTION_LIMIT).contains(&rows)
            || query_gate.len() != 2 * QUERY_HEADS * HEAD_WIDTH
            || output.len() != QUERY_HEADS * HEAD_WIDTH
            || keys.len() != values.len()
            || selection.iter().any(|&row| row >= keys.len() / KV_WIDTH)
        {
            return Ok(false);
        }
        self.packed.clear();
        if self.packed.try_reserve_exact(2 * SELECTION_LIMIT * KV_WIDTH).is_err() {
            return Ok(false);
        }
        if !self.pin_tried {
            self.pin_tried = true;
            if pin_attention_requested() {
                let bytes = self.packed.capacity() * std::mem::size_of::<f32>();
                let status = unsafe {
                    nova_cuda_host_register(context.handle.as_ptr(), self.packed.as_mut_ptr().cast(), bytes)
                };
                self.pinned = status == 0;
                eprintln!(
                    "cuda attention: packed rows {} ({} KiB)",
                    if self.pinned { "page-locked" } else { "not page-locked (register failed)" },
                    bytes / 1024
                );
            }
        }
        for plane in [keys, values] {
            for &row in selection {
                let offset = row * KV_WIDTH;
                self.packed.extend_from_slice(&plane[offset..offset + KV_WIDTH]);
            }
        }
        // All host buffers remain live until the native call finishes its stream.
        let status = unsafe {
            nova_cuda_attention(
                context.handle.as_ptr(),
                self.device.weights.as_ptr().cast(),
                self.device.bytes,
                rows as u32,
                self.packed.as_ptr(),
                query_gate.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "selected attention")?;
        Ok(output.iter().all(|value| value.is_finite()))
    }
}

/// An expert batch queued on the stream, not yet waited for.
struct Pending {
    count: usize,
    rows: usize,
    ranges: Vec<[FileRange; 3]>,
    /// Round 9 multi-lane batch: (lanes, columns, middle); outputs come from
    /// `nova_cuda_experts_lanes_wait`.
    lanes: Option<(usize, usize, usize)>,
}

struct Resident {
    allocation: Allocation,
    routed_at: Option<u64>,
}

// Each operation selects the owning CUDA device. A Backend exclusively owns
// its stream and waits for each operation before releasing the host buffers.
unsafe impl Send for Backend {}
// Shared access exposes only the Rust counters.
unsafe impl Sync for Backend {}

impl Backend {
    pub(super) fn new(
        options: CudaOptions,
        output_bytes: usize,
        max_columns: usize,
        max_rows: usize,
    ) -> io::Result<Self> {
        Self::new_with_attention(
            options,
            output_bytes,
            max_columns,
            max_rows,
            std::env::var("NOVA_CUDA_ATTENTION").is_ok_and(|value| value == "1"),
        )
    }

    pub(super) fn new_with_attention(
        options: CudaOptions,
        output_bytes: usize,
        max_columns: usize,
        max_rows: usize,
        attention_requested: bool,
    ) -> io::Result<Self> {
        if options.device < 0 || options.weight_budget_bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid CUDA options",
            ));
        }
        let (mut context, room) = Context::new(options, max_columns, max_rows)?;
        let attention_bytes = unsafe { nova_cuda_attention_bytes() };
        let attention = if attention_requested
            && max_columns >= 2 * QUERY_HEADS * HEAD_WIDTH
            && max_rows >= QUERY_HEADS * HEAD_WIDTH
            && room.min(options.weight_budget_bytes) > attention_bytes
        {
            context
                .allocate(attention_bytes)
                .ok()
                .flatten()
                .map(|device| AttentionWorkspace {
                    device,
                    packed: Vec::new(),
                    pinned: false,
                    pin_tried: false,
                })
        } else {
            None
        };
        let workspace_bytes = attention
            .as_ref()
            .map_or(0, |workspace| workspace.device.bytes);
        let budget = options.weight_budget_bytes.min(room.saturating_sub(workspace_bytes));
        // Keep enough room for the observed output and dense weights. Larger
        // budgets benefit experts instead of growing the fixed allowance.
        let fixed = (budget - budget / 4).min(MAX_PINNED_BYTES);
        let routed = budget - fixed;
        if std::env::var_os("NOVA_DBG_MD").is_some() { eprintln!("cuda vram: room {} MiB, budget {} MiB, fixed {} MiB, routed {} MiB", room / MIB, budget / MIB, fixed / MIB, routed / MIB); }
        let output = if output_bytes <= fixed {
            output_bytes
        } else {
            0
        };
        Ok(Self {
            weights: BTreeMap::new(),
            context,
            limits: [output, fixed - output, routed],
            resident: [0; 3],
            last_seen: BTreeMap::new(),
            routed_lru: BTreeSet::new(),
            token: 0,
            routed_upload_left: 0,
            accepting_weights: true,
            room_checks: 0,
            vram_refusals: 0,
            reserve_bytes: options.reserve_bytes,
            matvecs: 0,
            routed_hits: 0,
            routed_promotions: 0,
            pending: None,
            in_flight: Vec::new(),
            async_victim: std::env::var("NOVA_ASYNC_VICTIM").map_or(true, |value| value != "0"),
            group_cache: std::env::var("NOVA_GPU_GROUP_CACHE").map_or(true, |value| value != "0"),
            hot_placement: false,
            groups: BTreeMap::new(),
            slabs: Arc::new(Mutex::new(SlabPool::default())),
            slabs_on: std::env::var("NOVA_VRAM_SLABS").map_or(true, |value| value != "0"),
            spare: Vec::new(),
            evicted_experts: 0,
            partial_uploads: 0,
            states: BTreeMap::new(),
            attention_requested,
            attention,
            attention_tile_blocked: false,
            attention_gpu_calls: 0,
            attention_fallbacks: 0,
            prefill_open: false,
            prefill_need: 0,
            prefill_per_token: 0,
            prefill_shape: (0, 0),
            snapshots: BTreeMap::new(),
            snapshots_failed: false,
            snapshot_pool: Vec::new(),
            journals: BTreeMap::new(),
            dflash: Vec::new(),
            fallback: prefill_fallback_enabled(),
            rescues_left: RESCUES_PER_PROMPT,
            floor_bytes: floor_bytes(options.reserve_bytes),
            floor_on: false,
            stage_live: false,
            prefill_rescues: 0,
            prefill_rescued: 0,
            prefill_scratch_releases: 0,
            prefill_floor_allocations: 0,
        })
    }

    pub(super) fn try_attention(
        &mut self,
        keys: &[f32],
        values: &[f32],
        selection: &[usize],
        query_gate: &[f32],
        output: &mut [f32],
    ) -> bool {
        if !self.attention_requested || selection.len() < PARALLEL_ROWS {
            return false;
        }
        if self.pending.is_none() {
            if let Some(workspace) = &mut self.attention {
                match workspace.run(&mut self.context, keys, values, selection, query_gate, output) {
                    Ok(true) => {
                        self.attention_gpu_calls += 1;
                        return true;
                    }
                    Ok(false) => {}
                    Err(_) => self.attention = None,
                }
            }
        }
        self.attention_fallbacks += 1;
        false
    }

    /// Zero all GPU recurrent state for a new sequence.
    pub(super) fn reset_states(&mut self) -> io::Result<()> {
        self.idle()?;
        for state in self.states.values() {
            let status = unsafe {
                nova_cuda_zero(self.context.handle.as_ptr(), state.weights.as_ptr(), state.bytes)
            };
            check(status, "reset recurrent state")?;
        }
        self.attention_tile_blocked = false;
        Ok(())
    }

    /// Run a whole Gated DeltaNet block on the GPU. `requests` are, in order:
    /// qkv_gate, beta_alpha, conv1d, ssm_a, dt_bias, ssm_norm, ssm_out.
    /// Returns false when the weights or the state cannot be resident; then
    /// nothing was computed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delta(
        &mut self,
        model: &ModelFile,
        block: u32,
        requests: &[Projection<'_>; 7],
        cursor: usize,
        eps: f32,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let kinds = [Q8_0, BF16, F32, F32, F32, F32, Q8_0];
        if requests.iter().zip(kinds).any(|(r, k)| r.tensor.kind != k)
            || input.len() != 2048
            || output.len() != 2048
        {
            return Ok(false);
        }
        for request in requests {
            if !self.ensure(model, request, true, scratch)? {
                return Ok(false);
            }
        }
        if !self.states.contains_key(&block) {
            let bytes = unsafe { nova_cuda_delta_state_bytes() };
            let Some(state) = self.context.allocate(bytes)? else {
                return Ok(false);
            };
            let status =
                unsafe { nova_cuda_zero(self.context.handle.as_ptr(), state.weights.as_ptr(), bytes) };
            check(status, "zero recurrent state")?;
            self.states.insert(block, state);
        }
        let pointer = |index: usize| self.weights[&requests[index].range].allocation.weights.as_ptr();
        let state = self.states[&block].weights.as_ptr();
        let status = unsafe {
            nova_cuda_delta(
                self.context.handle.as_ptr(),
                state.cast(),
                cursor as u32,
                pointer(0).cast(),
                pointer(1).cast(),
                pointer(2).cast(),
                pointer(3).cast(),
                pointer(4).cast(),
                pointer(5).cast(),
                pointer(6).cast(),
                eps,
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "DeltaNet block")?;
        self.matvecs = self.matvecs.saturating_add(3);
        Ok(true)
    }

    fn idle(&self) -> io::Result<()> {
        if self.pending.is_some() {
            return Err(io::Error::other("CUDA expert batch is still pending"));
        }
        Ok(())
    }

    /// True when all three matrices of an expert are resident in VRAM.
    pub(super) fn has_expert(&self, ranges: &[FileRange; 3]) -> bool {
        ranges.iter().all(|range| self.weights.contains_key(range))
    }

    /// Queue the resident experts among `requests` without waiting. Returns a
    /// mask of the launched requests; their outputs arrive from `wait_experts`
    /// compacted in request order.
    pub(super) fn launch_experts(
        &mut self,
        requests: &[[FileRange; 3]],
        middle: usize,
        input: &[f32],
    ) -> io::Result<u32> {
        self.idle()?;
        if requests.len() > MAX_EXPERT_BATCH || input.is_empty() || middle == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid CUDA expert batch",
            ));
        }
        let mut batch = [NativeExpert::EMPTY; MAX_EXPERT_BATCH];
        let mut ranges = Vec::new();
        let mut mask = 0_u32;
        for (slot, request) in requests.iter().enumerate() {
            let [gate, up, down] = request;
            let (Some(gate), Some(up), Some(down)) = (
                self.weights.get(gate),
                self.weights.get(up),
                self.weights.get(down),
            ) else {
                continue;
            };
            batch[ranges.len()] =
                NativeExpert::new(&gate.allocation, &up.allocation, &down.allocation);
            ranges.push(*request);
            mask |= 1 << slot;
        }
        if ranges.is_empty() {
            return Ok(0);
        }
        // SAFETY: the descriptors borrow live allocations. No allocation is
        // freed or modified while `pending` is set (see `idle`).
        unsafe {
            self.context
                .experts_launch(&batch[..ranges.len()], middle, input)?
        };
        self.pending = Some(Pending {
            count: ranges.len(),
            rows: input.len(),
            ranges,
            lanes: None,
        });
        Ok(mask)
    }

    /// Round 9: queue the resident experts of several lanes in one launch.
    /// `requests[lane]` are that lane's experts; `inputs` holds the lanes'
    /// input vectors back to back. Returns one mask per lane; the outputs
    /// arrive from `wait_experts` compacted lane by lane in request order.
    /// Each output is computed with the single-lane kernel arithmetic.
    pub(super) fn launch_experts_lanes(
        &mut self,
        requests: &[Vec<[FileRange; 3]>],
        middle: usize,
        inputs: &[f32],
        masks: &mut Vec<u32>,
    ) -> io::Result<()> {
        self.idle()?;
        masks.clear();
        let lanes = requests.len();
        if lanes == 0 || lanes > MAX_LANES || inputs.len() % lanes != 0 || middle == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid CUDA lane batch"));
        }
        let columns = inputs.len() / lanes;
        let mut batch = Vec::with_capacity(MAX_LANE_BATCH);
        let mut lane_of = Vec::with_capacity(MAX_LANE_BATCH);
        let mut ranges = Vec::new();
        for (lane, list) in requests.iter().enumerate() {
            if list.len() > 32 {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "too many experts in a lane"));
            }
            let mut mask = 0_u32;
            for (slot, request) in list.iter().enumerate() {
                let [gate, up, down] = request;
                let (Some(gate), Some(up), Some(down)) =
                    (self.weights.get(gate), self.weights.get(up), self.weights.get(down))
                else {
                    continue;
                };
                if batch.len() == MAX_LANE_BATCH {
                    continue; // computed on the CPU instead
                }
                batch.push(NativeExpert::new(&gate.allocation, &up.allocation, &down.allocation));
                lane_of.push(lane as u32);
                ranges.push(*request);
                mask |= 1 << slot;
            }
            masks.push(mask);
        }
        if batch.is_empty() {
            return Ok(());
        }
        // SAFETY: the descriptors borrow live allocations, kept unchanged
        // while `pending` is set (see `idle`); `inputs` is copied before return.
        let status = unsafe {
            nova_cuda_experts_lanes_launch(
                self.context.handle.as_ptr(),
                batch.as_ptr(),
                lane_of.as_ptr(),
                batch.len(),
                lanes,
                columns,
                middle,
                columns,
                inputs.as_ptr(),
            )
        };
        check(status, "Q8 lane expert launch")?;
        self.pending = Some(Pending {
            count: batch.len(),
            rows: columns,
            ranges,
            lanes: Some((lanes, columns, middle)),
        });
        Ok(())
    }

    /// Round 9: make sure block `block` has `count` snapshot buffers. False
    /// when the state is not on the GPU or VRAM is short (verify is refused
    /// before any state changes).
    pub(super) fn ensure_snapshots(&mut self, block: u32, count: usize) -> io::Result<bool> {
        self.idle()?;
        let Some(state) = self.states.get(&block) else {
            return Ok(false);
        };
        let bytes = state.bytes;
        if self.snapshots_failed {
            return Ok(false);
        }
        let have = self.snapshots.get(&block).map_or(0, Vec::len);
        for _ in have..count {
            if let Some(index) = self.snapshot_pool.iter().position(|a| a.bytes == bytes) {
                let allocation = self.snapshot_pool.swap_remove(index);
                self.snapshots.entry(block).or_default().push(allocation);
                continue;
            }
            match self.context.allocate(bytes)? {
                Some(allocation) => self.snapshots.entry(block).or_default().push(allocation),
                None => {
                    self.snapshots_failed = true;
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Round 9: copy block `block`'s DeltaNet state into lane snapshot `slot`
    /// (queued on the decode stream, no wait). False when the state is not
    /// on the GPU or no VRAM is left for the snapshot.
    pub(super) fn delta_snapshot(&mut self, block: u32, slot: usize) -> io::Result<bool> {
        self.idle()?;
        let Some(state) = self.states.get(&block) else {
            return Ok(false);
        };
        let (src, bytes) = (state.weights.as_ptr(), state.bytes);
        if self.snapshots_failed {
            return Ok(false);
        }
        let have = self.snapshots.get(&block).map_or(0, Vec::len);
        if have <= slot {
            for _ in have..=slot {
                match self.context.allocate(bytes)? {
                    Some(allocation) => self.snapshots.entry(block).or_default().push(allocation),
                    None => {
                        self.snapshots_failed = true;
                        return Ok(false);
                    }
                }
            }
        }
        let dst = self.snapshots[&block][slot].weights.as_ptr();
        let status = unsafe { nova_cuda_device_copy(self.context.handle.as_ptr(), dst, src, bytes) };
        check(status, "DeltaNet snapshot")?;
        Ok(true)
    }

    /// Round 9: put lane snapshot `slot` back as block `block`'s state.
    pub(super) fn delta_restore(&mut self, block: u32, slot: usize) -> io::Result<bool> {
        self.idle()?;
        let (Some(state), Some(saved)) = (
            self.states.get(&block),
            self.snapshots.get(&block).and_then(|list| list.get(slot)),
        ) else {
            return Ok(false);
        };
        let status = unsafe {
            nova_cuda_device_copy(
                self.context.handle.as_ptr(),
                state.weights.as_ptr(),
                saved.weights.as_ptr(),
                state.bytes,
            )
        };
        check(status, "DeltaNet restore")?;
        Ok(true)
    }

    /// Round 9: VRAM held by speculative state snapshots.
    pub(super) fn reserve_journal(&mut self, block: u32) -> io::Result<bool> {
        if self.journals.contains_key(&block) { return Ok(true); }
        let bytes = unsafe { nova_cuda_delta_journal_bytes() };
        match self.context.allocate(bytes)? {
            Some(allocation) => { self.journals.insert(block, allocation); Ok(true) }
            None => Ok(false),
        }
    }

    /// Round 10: a new device buffer holding `bytes` (DFlash 2 weights);
    /// `None` when VRAM is short. Kept until `dflash_free`.
    pub(super) fn dflash_upload(&mut self, bytes: &[u8]) -> io::Result<Option<*mut c_void>> {
        self.idle()?;
        let Some(allocation) = self.context.allocate(bytes.len().max(4))? else {
            return Ok(None);
        };
        // One upload call takes at most CHUNK_BYTES (the staging buffer).
        for (index, chunk) in bytes.chunks(CHUNK_BYTES).enumerate() {
            self.context.upload(&allocation, index * CHUNK_BYTES, chunk)?;
        }
        let ptr = allocation.weights.as_ptr();
        self.dflash.push(allocation);
        Ok(Some(ptr))
    }

    /// Round 10: a zeroed device buffer (DFlash 2 K/V rings).
    pub(super) fn dflash_zeroed(&mut self, bytes: usize) -> io::Result<Option<*mut c_void>> {
        self.idle()?;
        let Some(allocation) = self.context.allocate(bytes.max(4))? else {
            return Ok(None);
        };
        let status = unsafe { nova_cuda_zero(self.context.handle.as_ptr(), allocation.weights.as_ptr(), allocation.bytes) };
        check(status, "zero DFlash ring")?;
        let ptr = allocation.weights.as_ptr();
        self.dflash.push(allocation);
        Ok(Some(ptr))
    }

    /// Round 10: drop the DFlash 2 drafter's VRAM.
    pub(super) fn dflash_free(&mut self) {
        if self.idle().is_ok() {
            self.dflash.clear();
        }
    }

    pub(super) fn dflash_bytes(&self) -> usize {
        self.dflash.iter().map(|a| a.bytes).sum()
    }

    pub(super) fn dflash_layout_ok(&self) -> bool {
        let native = unsafe { nova_cuda_dflash_model_bytes() };
        native == std::mem::size_of::<NativeDFlash>()
    }

    pub(super) fn dflash_commit(&mut self, model: &NativeDFlash, taps: &[f32], count: usize, pos0: usize) -> io::Result<()> {
        self.idle()?;
        if taps.len() < count * 5 * 2048 {
            return Err(io::Error::other("DFlash commit: taps too short"));
        }
        let status = unsafe {
            nova_cuda_dflash_commit(self.context.handle.as_ptr(), model, taps.as_ptr(), count, pos0)
        };
        check(status, "DFlash commit")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash_draft(
        &mut self,
        model: &NativeDFlash,
        embeds: &[f32],
        rows: usize,
        pos0: usize,
        lo_min: usize,
        normed: &mut [f32],
        selector: &mut [f32],
    ) -> io::Result<()> {
        self.idle()?;
        if embeds.len() < rows * 2048 || normed.len() < (rows - 1) * 2048 || selector.len() < (rows - 1) * 256 {
            return Err(io::Error::other("DFlash draft: buffers too short"));
        }
        let status = unsafe {
            nova_cuda_dflash_draft(
                self.context.handle.as_ptr(),
                model,
                embeds.as_ptr(),
                rows,
                pos0,
                lo_min,
                normed.as_mut_ptr(),
                selector.as_mut_ptr(),
            )
        };
        check(status, "DFlash draft")
    }

    /// Round 10: rows of the last tile's attention-side mixer output.
    pub(super) fn tile_hidden(&mut self, tokens: usize, first: usize, count: usize, out: &mut [f32]) -> io::Result<()> {
        self.idle()?;
        if out.len() < count * 2048 {
            return Err(io::Error::other("tile hidden: output too short"));
        }
        let status = unsafe {
            nova_cuda_tile_hidden(self.context.handle.as_ptr(), tokens, first, count, out.as_mut_ptr())
        };
        check(status, "tile hidden rows")
    }

    /// Round 10: the attention-side mixer output of the last fused decode call.
    pub(super) fn mixer_hidden(&mut self, out: &mut [f32]) -> io::Result<()> {
        self.idle()?;
        if out.len() < 2048 {
            return Err(io::Error::other("mixer hidden: output too short"));
        }
        let status = unsafe { nova_cuda_mixer_hidden(self.context.handle.as_ptr(), out.as_mut_ptr()) };
        check(status, "mixer hidden")
    }

    pub(super) fn replay_delta(
        &mut self, model: &ModelFile, block: u32, cursor: usize, tokens: usize,
        requests: &[Projection<'_>; 4], eps: f32, scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        if !self.ensure_all(model, requests, scratch)? { return Ok(false); }
        if !self.delta_restore(block, 0)? { return Ok(false); }
        let (Some(state), Some(journal)) = (self.states.get(&block), self.journals.get(&block)) else {
            return Ok(false);
        };
        let w = |i: usize| self.weights[&requests[i].range].allocation.weights.as_ptr().cast::<f32>();
        check(unsafe {
            nova_cuda_delta_replay(self.context.handle.as_ptr(), tokens, state.weights.as_ptr().cast(),
                cursor as u32, journal.weights.as_ptr().cast(), w(0), w(1), w(2), w(3), eps)
        }, "DeltaNet journal replay")?;
        Ok(true)
    }

    pub(super) fn snapshot_bytes(&self) -> usize {
        self.snapshots.values().flatten().map(|a| a.bytes).sum::<usize>()
            + self.snapshot_pool.iter().map(|a| a.bytes).sum::<usize>()
            + self.journals.values().map(|a| a.bytes).sum::<usize>()
    }

    /// Round 9: reserve `count` DeltaNet snapshot buffers now, while VRAM is
    /// still free (experts fill it during decoding). Returns how many.
    pub(super) fn reserve_snapshots(&mut self, count: usize) -> io::Result<usize> {
        let bytes = unsafe { nova_cuda_delta_state_bytes() };
        let mut reserved = 0;
        while reserved < count {
            match self.context.allocate(bytes)? {
                Some(allocation) => self.snapshot_pool.push(allocation),
                None => break,
            }
            reserved += 1;
        }
        Ok(reserved)
    }

    /// Round 9: drop the snapshot buffers (verify turned off or VRAM pressure).
    pub(super) fn drop_snapshots(&mut self) {
        if self.pending.is_none() {
            self.snapshots.clear();
            self.snapshot_pool.clear();
            self.journals.clear();
            self.snapshots_failed = false;
        }
    }

    /// Round 9: a resident output-head (or other fixed) matrix applied to
    /// several input vectors at once with the exact warp GEMM. False when the
    /// matrix is not resident (nothing computed).
    pub(super) fn project_lanes(
        &mut self,
        model: &ModelFile,
        request: Projection<'_>,
        inputs: &[f32],
        lanes: usize,
        outputs: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        if lanes == 0 || lanes > MAX_LANES || inputs.len() % lanes != 0 || outputs.len() % lanes != 0 {
            return Ok(false);
        }
        let (kind, range) = (request.tensor.kind, request.range);
        if !self.ensure(model, &request, false, scratch)? {
            return Ok(false);
        }
        let entry = &self.weights[&range];
        let status = unsafe {
            nova_cuda_matvec_lanes(
                self.context.handle.as_ptr(),
                entry.allocation.weights.as_ptr(),
                entry.allocation.bytes,
                kind,
                inputs.len() / lanes,
                outputs.len() / lanes,
                lanes,
                inputs.as_ptr(),
                outputs.as_mut_ptr(),
            )
        };
        check(status, "lane matrix multiply")?;
        self.matvecs = self.matvecs.saturating_add(lanes as u64);
        Ok(true)
    }

    /// Wait for the batch from `launch_experts`. Returns the expert count.
    pub(super) fn wait_experts(&mut self, output: &mut [f32]) -> io::Result<usize> {
        let Some(pending) = self.pending.take() else {
            return Ok(0);
        };
        if output.len() < pending.count * pending.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "short CUDA expert output buffer",
            ));
        }
        if let Some((lanes, columns, middle)) = pending.lanes {
            let status = unsafe {
                nova_cuda_experts_lanes_wait(
                    self.context.handle.as_ptr(),
                    pending.count,
                    lanes,
                    columns,
                    middle,
                    pending.rows,
                    output.as_mut_ptr(),
                )
            };
            check(status, "Q8 lane expert batch")?;
        } else {
            self.context
                .experts_wait(pending.count, pending.rows, output)?;
        }
        self.matvecs = self.matvecs.saturating_add(3 * pending.count as u64);
        for ranges in &pending.ranges {
            for &range in ranges {
                self.record_routed_hit(range);
            }
        }
        Ok(pending.count)
    }

    /// Experts committed to VRAM by the group cache (in flight included).
    pub(super) fn committed_experts(&self) -> usize {
        self.groups.len() / 3
    }

    pub(super) fn stats(&self) -> CudaStats {
        let slab_usage = self.slabs.lock().unwrap().usage();
        let routed: Vec<FileRange> = self
            .weights
            .iter()
            .filter(|(_, entry)| entry.routed_at.is_some())
            .map(|(&range, _)| range)
            .collect();
        let mut complete = 0;
        for range in &routed {
            if let Some(group) = self.groups.get(range) {
                // Count each complete expert once, at its first matrix.
                if group[0] == *range && group.iter().all(|r| self.weights.contains_key(r)) {
                    complete += 1;
                }
            }
        }
        CudaStats {
            routed_matrices: routed.len(),
            complete_experts: complete,
            incomplete_matrices: routed.len().saturating_sub(3 * complete),
            spare_buffers: self.spare.len(),
            evicted_experts: self.evicted_experts,
            partial_uploads: self.partial_uploads,
            slab_reserved_bytes: slab_usage.1,
            slab_used_bytes: slab_usage.2,
            prefill_rescues: self.prefill_rescues,
            prefill_rescued: self.prefill_rescued,
            vram_refusals: self.vram_refusals,
            prefill_scratch_releases: self.prefill_scratch_releases,
            prefill_floor_allocations: self.prefill_floor_allocations,
            weight_budget_bytes: self.limits.iter().sum(),
            resident_weight_bytes: self.resident.iter().sum(),
            matvecs: self.matvecs,
            routed_hits: self.routed_hits,
            routed_promotions: self.routed_promotions,
            attention_gpu_calls: self.attention_gpu_calls,
            attention_fallbacks: self.attention_fallbacks,
            attention_workspace_bytes: self
                .attention
                .as_ref()
                .map_or(0, |workspace| workspace.device.bytes),
        }
    }

    /// Give slab chunks with no slot in use back to the driver.
    fn trim_slabs(&mut self) {
        let freed = self.slabs.lock().unwrap().trim();
        drop(freed);
    }

    fn mem_free(&self) -> Option<usize> {
        let (mut free, mut total) = (0usize, 0usize);
        let status = unsafe { nova_cuda_mem_info(self.context.handle.as_ptr(), &mut free, &mut total) };
        (status == 0).then_some(free)
    }

    /// Before a prompt: make sure the prompt scratch fits by dropping the
    /// least recently used routed experts that decode added to VRAM.
    pub(super) fn begin_prefill(&mut self, tile_tokens: usize, rows: usize) {
        self.prefill_open = true;
        self.rescues_left = RESCUES_PER_PROMPT;
        // r10.5: a refusal pauses new allocations and `check_room` (which
        // resumes them) does not run during prompts. Look once here, so one
        // refused prompt does not refuse every later one.
        if !self.accepting_weights
            && self.mem_free().is_some_and(|free| free >= self.reserve_bytes + 64 * MIB)
        {
            self.accepting_weights = true;
            self.room_checks = 0;
            eprintln!("cuda vram: room again before a prompt, weight allocations resumed");
        }
        self.prefill_shape = (self.prefill_shape.0.max(tile_tokens), rows);
        if self.pending.is_some() || !vram_lending() {
            return;
        }
        // Scratch = fixed part (expert ring, KV rows of the attention tiles)
        // + a part that grows with the tile. Until a prompt was measured,
        // assume the largest scratch seen on this card (~2.6 GiB).
        let estimate = if self.prefill_per_token > 0 {
            PREFILL_FIXED + rows * PREFILL_PER_ROW + self.prefill_per_token * tile_tokens
        } else {
            2600 * MIB
        };
        let want = estimate + estimate / 5 + PREFILL_MARGIN;
        let mut dropped = 0usize;
        while {
            self.trim_slabs();
            self.mem_free().is_some_and(|free| free < want)
        } {
            if let Some(spare) = self.spare.pop() {
                self.resident[WeightClass::Routed as usize] -= spare.bytes;
                dropped += spare.bytes;
                continue;
            }
            let Some(&(_, range)) = self.routed_lru.first() else { break };
            // Whole expert: a lone matrix would only be dead VRAM.
            for allocation in self.detach_expert(range) {
                self.resident[WeightClass::Routed as usize] -= allocation.bytes;
                dropped += allocation.bytes;
            }
        }
        if dropped > 0 && std::env::var_os("NOVA_DBG_MD").is_some() {
            eprintln!("vram: dropped {} MiB of routed experts before a prompt", dropped / MIB);
        }
    }

    /// First decode step after a prompt: give the prompt scratch back and let
    /// routed experts use that VRAM again.
    pub(super) fn end_prefill(&mut self) {
        if !self.prefill_open || self.pending.is_some() {
            return;
        }
        self.prefill_open = false;
        if !vram_lending() {
            return;
        }
        let before = self.mem_free();
        let status = unsafe { nova_cuda_release_prefill(self.context.handle.as_ptr()) };
        let after = self.mem_free();
        if status == 0 {
            if let (Some(before), Some(after)) = (before, after) {
                let freed = after.saturating_sub(before);
                self.prefill_need = self.prefill_need.max(freed);
                let (tokens, rows) = self.prefill_shape;
                if tokens > 0 {
                    let variable = freed.saturating_sub(PREFILL_FIXED + rows * PREFILL_PER_ROW);
                    self.prefill_per_token = self.prefill_per_token.max(variable / tokens).max(MIN_PER_TOKEN);
                }
            }
            self.accepting_weights = true;
            if std::env::var_os("NOVA_DBG_MD").is_some() {
                eprintln!("cuda vram: prompt scratch released, free {:?} -> {:?} MiB", before.map(|b| b / MIB), after.map(|a| a / MIB));
            }
        }
        self.prefill_shape = (0, 0);
        if std::env::var_os("NOVA_DBG_MD").is_some() {
            eprintln!("vram: released prompt scratch, free {:?} -> {:?} MiB, need {} MiB", before.map(|b| b / MIB), after.map(|b| b / MIB), self.prefill_need / MIB);
        }
    }

    /// r10.5: a failed request (the sequence was reset) closes its prompt:
    /// the scratch goes back to the driver and new allocations may be tried
    /// again (the driver-side reserve check still guards each one).
    pub(super) fn abort_prefill(&mut self) {
        if self.pending.is_some() {
            return;
        }
        let was_open = self.prefill_open;
        self.prefill_open = false;
        self.set_floor(false);
        if was_open && self.fallback {
            self.release_scratch();
            self.accepting_weights = true;
            self.room_checks = 0;
        }
    }

    /// Free VRAM above the reserve (negative when the driver has less).
    pub(super) fn free_above_reserve(&self) -> Option<i64> {
        self.mem_free().map(|free| free as i64 - self.reserve_bytes as i64)
    }

    /// Give the prompt scratch back to the driver (not while an expert stage
    /// is live or streams are resident: the native side refuses then).
    fn release_scratch(&mut self) -> bool {
        if self.stage_live || self.pending.is_some() {
            return false;
        }
        let before = self.mem_free();
        let status = unsafe { nova_cuda_release_prefill(self.context.handle.as_ptr()) };
        let after = self.mem_free();
        if status != 0 {
            return false;
        }
        let freed = match (before, after) {
            (Some(before), Some(after)) => after.saturating_sub(before),
            _ => 0,
        };
        if freed > 0 {
            self.prefill_scratch_releases += 1;
        }
        freed > 0
    }

    /// Drop spare buffers and then the coldest routed experts until `want`
    /// bytes are free or nothing is left to drop. Returns the bytes dropped.
    fn drop_routed_until(&mut self, want: usize) -> usize {
        let mut dropped = 0usize;
        while {
            self.trim_slabs();
            self.mem_free().is_some_and(|free| free < want)
        } {
            if let Some(spare) = self.spare.pop() {
                self.resident[WeightClass::Routed as usize] -= spare.bytes;
                dropped += spare.bytes;
                continue;
            }
            let Some(&(_, range)) = self.routed_lru.first() else { break };
            let buffers = self.detach_expert(range);
            if buffers.is_empty() {
                continue;
            }
            for allocation in buffers {
                self.resident[WeightClass::Routed as usize] -= allocation.bytes;
                dropped += allocation.bytes;
            }
        }
        dropped
    }

    /// Let the allocations of the current tile go down to the reserve floor
    /// (true) or back to the normal reserve (false).
    pub(super) fn set_floor(&mut self, on: bool) -> bool {
        if on == self.floor_on {
            return true;
        }
        if on && self.floor_bytes >= self.reserve_bytes {
            return false;
        }
        let reserve = if on { self.floor_bytes } else { self.reserve_bytes };
        let status = unsafe { nova_cuda_set_reserve(self.context.handle.as_ptr(), reserve) };
        if status == 0 {
            self.floor_on = on;
            if on {
                eprintln!(
                    "cuda vram: prompt fallback: reserve lowered to its floor {} MiB for this tile (normal {} MiB)",
                    self.floor_bytes / MIB,
                    self.reserve_bytes / MIB
                );
            }
        }
        status == 0
    }

    /// Between prompt tiles (no stage, streams not resident): free routed
    /// experts and the prompt scratch so the next attempt has room. Returns
    /// the driver's free VRAM afterwards.
    pub(super) fn prefill_relieve(&mut self, want_above_reserve: usize) -> Option<usize> {
        if self.pending.is_some() {
            return self.mem_free();
        }
        let before = self.mem_free().unwrap_or(0);
        let dropped = self.drop_routed_until(self.reserve_bytes + want_above_reserve);
        let released = self.release_scratch();
        self.accepting_weights = true;
        self.room_checks = 0;
        let after = self.mem_free();
        eprintln!(
            "cuda vram: prompt fallback: freed VRAM before a retry: routed experts {} MiB, prompt scratch {}, driver free {} -> {} MiB (reserve {} MiB)",
            dropped / MIB,
            if released { "released" } else { "not held" },
            before / MIB,
            after.unwrap_or(0) / MIB,
            self.reserve_bytes / MIB
        );
        after
    }

    /// r10.5 first rung, inside a GPU call before anything is written: a
    /// fixed weight of a prompt tile was refused. Free routed experts (and
    /// the prompt scratch when nothing holds it), then try once more; at the
    /// floor rung the reserve is already lowered by `set_floor`.
    fn rescue_allocation(&mut self, class: WeightClass, bytes: usize) -> io::Result<Option<Allocation>> {
        let slot = class as usize;
        if !self.fallback
            || !self.prefill_open
            || class == WeightClass::Routed
            || self.rescues_left == 0
            || self.pending.is_some()
            || bytes > self.limits[slot].saturating_sub(self.resident[slot])
        {
            return Ok(None);
        }
        self.rescues_left -= 1;
        self.prefill_rescues += 1;
        let want = self.reserve_bytes.min(if self.floor_on { self.floor_bytes } else { usize::MAX })
            + bytes
            + 16 * MIB;
        let dropped = self.drop_routed_until(want);
        // The prompt scratch is re-created by the next tile call; streams that
        // are resident on the device make the native side keep it.
        let released = self
            .mem_free()
            .is_some_and(|free| free < want)
            && self.release_scratch();
        self.accepting_weights = true;
        self.room_checks = 0;
        let allocation = self.allocate(class, bytes)?;
        if allocation.is_some() {
            self.prefill_rescued += 1;
            if self.floor_on {
                self.prefill_floor_allocations += 1;
            }
        }
        eprintln!(
            "cuda vram: prompt fallback: {} KiB weight retry after freeing routed experts {} MiB{}: {} (driver free {} MiB, reserve {} MiB)",
            bytes / 1024,
            dropped / MIB,
            if released { " and the prompt scratch" } else { "" },
            if allocation.is_some() { "fits" } else { "still refused" },
            self.mem_free().unwrap_or(0) / MIB,
            if self.floor_on { self.floor_bytes } else { self.reserve_bytes } / MIB
        );
        Ok(allocation)
    }

    /// Follow other programs' VRAM use during a sequence. After a refused
    /// allocation, new ones resume once the reserve plus two slab chunks was
    /// free at two checks in a row; when another program takes more than half
    /// of the reserve, the coldest routed experts go back to the driver until
    /// three quarters of it are free again. The gap between the two limits
    /// keeps experts from moving back and forth.
    fn check_room(&mut self) {
        if self.prefill_open || self.pending.is_some() || !self.in_flight.is_empty() {
            return;
        }
        let Some(free) = self.mem_free() else { return };
        if free < self.reserve_bytes / 2 {
            self.accepting_weights = false;
            self.room_checks = 0;
            let want = self.reserve_bytes / 4 * 3;
            let mut dropped = 0usize;
            while dropped < 512 * MIB && {
                self.trim_slabs();
                self.mem_free().is_some_and(|free| free < want)
            } {
                if let Some(spare) = self.spare.pop() {
                    self.resident[WeightClass::Routed as usize] -= spare.bytes;
                    dropped += spare.bytes;
                    continue;
                }
                let Some(&(_, range)) = self.routed_lru.first() else { break };
                for allocation in self.detach_expert(range) {
                    self.resident[WeightClass::Routed as usize] -= allocation.bytes;
                    dropped += allocation.bytes;
                }
            }
            eprintln!(
                "cuda vram: pressure from other programs at token {} (driver free {} MiB), released {} MiB of routed experts, free now {} MiB",
                self.token, free / MIB, dropped / MIB, self.mem_free().unwrap_or(0) / MIB
            );
        } else if !self.accepting_weights {
            self.room_checks = if free >= self.reserve_bytes + 64 * MIB { self.room_checks + 1 } else { 0 };
            if self.room_checks >= 2 {
                self.room_checks = 0;
                self.accepting_weights = true;
                if self.vram_refusals.is_power_of_two() || self.vram_refusals % 64 == 0 {
                    eprintln!("cuda vram: room again at token {} (driver free {} MiB), weight allocations resumed", self.token, free / MIB);
                }
            }
        }
    }

    pub(super) fn begin_token(&mut self) {
        self.token = self.token.wrapping_add(1);
        if self.token % 32 == 0 {
            self.check_room();
        }
        if self.token % 64 == 0 && std::env::var_os("NOVA_DBG_MD").is_some() {
            eprintln!("vram resident MiB {:?} limits {:?} accepting {} promotions {} free {} MiB spare {} slabs {:?}", self.resident.map(|b| b / MIB), self.limits.map(|b| b / MIB), self.accepting_weights, self.routed_promotions, self.mem_free().unwrap_or(0) / MIB, self.spare.len(), { let (c, r, u) = self.slabs.lock().unwrap().usage(); (c, r / MIB, u / MIB) });
        }
        if self.token == 0 {
            self.last_seen.clear();
            self.routed_lru.clear();
            for (&range, entry) in &mut self.weights {
                if let Some(last) = &mut entry.routed_at {
                    *last = 0;
                    self.routed_lru.insert((0, range));
                }
            }
        } else if self.token % ROUTED_REUSE_WINDOW == 0 {
            let token = self.token;
            self.last_seen
                .retain(|_, last| token.saturating_sub(*last) <= ROUTED_REUSE_WINDOW);
        }
        self.routed_upload_left = std::env::var("NOVA_VRAM_UPLOAD_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(ROUTED_UPLOAD_BYTES_PER_TOKEN, |mib| mib * MIB);
    }

    /// Try a resident matrix, or load a dense matrix on first use when it fits.
    pub(super) fn project(
        &mut self,
        model: &ModelFile,
        request: Projection<'_>,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let (kind, range, class) = (request.tensor.kind, request.range, request.class);
        if !self.ensure(model, &request, false, scratch)? {
            return Ok(false);
        }
        let entry = &self.weights[&range];
        self.context.matvec(&entry.allocation, kind, input, output)?;
        self.matvecs = self.matvecs.saturating_add(1);
        if class == WeightClass::Routed {
            self.record_routed_hit(range);
        }
        Ok(true)
    }

    /// Make a fixed (non-routed) matrix resident, uploading it on first use.
    /// `force` admits matrices below the dense size threshold.
    fn ensure(
        &mut self,
        model: &ModelFile,
        request: &Projection<'_>,
        force: bool,
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        let Projection {
            tensor,
            start,
            range,
            class,
        } = *request;
        if self.weights.contains_key(&range) {
            return Ok(true);
        }
        if class == WeightClass::Routed
            || (class == WeightClass::Dense && range.len() < MIN_DENSE_BYTES && !force)
        {
            return Ok(false);
        }
        let weights = match self.allocate(class, range.len())? {
            Some(weights) => weights,
            None => match self.rescue_allocation(class, range.len())? {
                Some(weights) => weights,
                None => return Ok(false),
            },
        };
        for at in (0..range.len()).step_by(CHUNK_BYTES) {
            let size = (range.len() - at).min(CHUNK_BYTES);
            let part = model.tensor_range(tensor, start + at as u64, size)?;
            let bytes = direct_read(model, part, scratch)?;
            self.context.upload(&weights, at, bytes)?;
        }
        self.insert(class, range, weights);
        Ok(true)
    }

    /// Several fixed matrices sharing one input, in one round trip. Outputs
    /// are concatenated. Returns false (and computes nothing) unless every
    /// matrix is or can be made resident.
    pub(super) fn project_many(
        &mut self,
        model: &ModelFile,
        requests: &[Projection<'_>],
        input: &[f32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        if requests.len() > MAX_MANY {
            return Ok(false);
        }
        for request in requests {
            if !self.ensure(model, request, true, scratch)? {
                return Ok(false);
            }
        }
        let mut items = [NativeMany::EMPTY; MAX_MANY];
        let mut rows = 0;
        for (item, request) in items.iter_mut().zip(requests) {
            let allocation = &self.weights[&request.range].allocation;
            let row_count = rows_of(request)?;
            *item = NativeMany {
                weights: allocation.weights.as_ptr(),
                bytes: allocation.bytes,
                kind: request.tensor.kind,
                rows: row_count,
            };
            rows += row_count;
        }
        if output.len() != rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fused projection output length",
            ));
        }
        let status = unsafe {
            nova_cuda_matvec_many(
                self.context.handle.as_ptr(),
                items.as_ptr(),
                requests.len(),
                input.len(),
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "fused matrix-vector multiply")?;
        self.matvecs = self.matvecs.saturating_add(requests.len() as u64);
        Ok(true)
    }

    /// r10.5 preflight: make every fixed matrix of a prompt tile resident
    /// before the tile changes any state. False when one cannot be.
    pub(super) fn ensure_prefill(
        &mut self,
        model: &ModelFile,
        requests: &[Projection<'_>],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        self.ensure_all(model, requests, scratch)
    }

    fn ensure_all(
        &mut self,
        model: &ModelFile,
        requests: &[Projection<'_>],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        for request in requests {
            if !self.ensure(model, request, true, scratch)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Recurrent state of a DeltaNet block as bytes, if it lives on the GPU.
    pub(super) fn read_state(&mut self, block: u32) -> io::Result<Option<Vec<u8>>> {
        self.idle()?;
        let Some(state) = self.states.get(&block) else {
            return Ok(None);
        };
        let mut host = vec![0u8; state.bytes];
        let status = unsafe {
            nova_cuda_state_copy(
                self.context.handle.as_ptr(),
                state.weights.as_ptr(),
                host.as_mut_ptr().cast(),
                state.bytes,
                0,
            )
        };
        check(status, "read recurrent state")?;
        Ok(Some(host))
    }

    /// Puts a saved recurrent state back; false when it cannot be resident.
    pub(super) fn write_state(&mut self, block: u32, bytes: &[u8]) -> io::Result<bool> {
        self.idle()?;
        if bytes.len() != unsafe { nova_cuda_delta_state_bytes() } {
            return Ok(false);
        }
        let Some(device) = self.delta_state(block)? else {
            return Ok(false);
        };
        let status = unsafe {
            nova_cuda_state_copy(
                self.context.handle.as_ptr(),
                device,
                bytes.as_ptr() as *mut c_void,
                bytes.len(),
                1,
            )
        };
        check(status, "write recurrent state")?;
        Ok(true)
    }

    fn delta_state(&mut self, block: u32) -> io::Result<Option<*mut c_void>> {
        if !self.states.contains_key(&block) {
            let bytes = unsafe { nova_cuda_delta_state_bytes() };
            let Some(state) = self.context.allocate(bytes)? else {
                return Ok(None);
            };
            let status = unsafe {
                nova_cuda_zero(self.context.handle.as_ptr(), state.weights.as_ptr(), bytes)
            };
            check(status, "zero recurrent state")?;
            self.states.insert(block, state);
        }
        Ok(Some(self.states[&block].weights.as_ptr()))
    }

    /// Attention-side mixer followed by a DeltaNet block, in one round trip.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_delta(
        &mut self,
        model: &ModelFile,
        mixer: &[Projection<'_>; 3],
        delta: &[Projection<'_>; 7],
        block: u32,
        cursor: usize,
        eps: f32,
        streams: &[f32],
        output: &mut [f32],
        inject: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let mixer_kinds = [F32, BF16, BF16];
        let delta_kinds = [Q8_0, BF16, F32, F32, F32, F32, Q8_0];
        if mixer.iter().zip(mixer_kinds).any(|(r, k)| r.tensor.kind != k)
            || delta.iter().zip(delta_kinds).any(|(r, k)| r.tensor.kind != k)
            || streams.len() != 8192
            || output.len() != 2048
            || inject.len() != 4
            || rows_of(&mixer[1])? != 260
        {
            return Ok(false);
        }
        if !self.ensure_all(model, mixer, scratch)? || !self.ensure_all(model, delta, scratch)? {
            return Ok(false);
        }
        let Some(state) = self.delta_state(block)? else {
            return Ok(false);
        };
        let m = |index: usize| self.weights[&mixer[index].range].allocation.weights.as_ptr();
        let d = |index: usize| self.weights[&delta[index].range].allocation.weights.as_ptr();
        let status = unsafe {
            nova_cuda_mixer_delta(
                self.context.handle.as_ptr(),
                m(0).cast(),
                m(1).cast(),
                260,
                m(2).cast(),
                state.cast(),
                cursor as u32,
                d(0).cast(),
                d(1).cast(),
                d(2).cast(),
                d(3).cast(),
                d(4).cast(),
                d(5).cast(),
                d(6).cast(),
                eps,
                streams.as_ptr(),
                output.as_mut_ptr(),
                inject.as_mut_ptr(),
            )
        };
        check(status, "mixer and DeltaNet block")?;
        self.matvecs = self.matvecs.saturating_add(5);
        Ok(true)
    }

    /// Mixer for a prompt tile: `streams` is tokens x 8192, `hidden` tokens x
    /// 2048 and `inject` tokens x 4.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_tile(
        &mut self,
        model: &ModelFile,
        mixer: &[Projection<'_>; 3],
        tokens: usize,
        eps: f32,
        streams: &[f32],
        hidden: &mut [f32],
        inject: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let mixer_kinds = [F32, BF16, BF16];
        if tokens == 0
            || mixer.iter().zip(mixer_kinds).any(|(r, k)| r.tensor.kind != k)
            || streams.len() != tokens * 8192
            || hidden.len() != tokens * 2048
            || inject.len() != tokens * 4
            || rows_of(&mixer[1])? != 260
        {
            return Ok(false);
        }
        if !self.ensure_all(model, mixer, scratch)? {
            return Ok(false);
        }
        let m = |index: usize| self.weights[&mixer[index].range].allocation.weights.as_ptr();
        let status = unsafe {
            nova_cuda_mixer_tile(
                self.context.handle.as_ptr(),
                tokens,
                m(0).cast(),
                m(1).cast(),
                260,
                m(2).cast(),
                eps,
                streams.as_ptr(),
                hidden.as_mut_ptr(),
                inject.as_mut_ptr(),
            )
        };
        check(status, "mixer tile")?;
        self.matvecs = self.matvecs.saturating_add(2 * tokens as u64);
        Ok(true)
    }

    /// Several matrices over a tile of inputs (`tokens` x columns). Each
    /// token's output row holds every matrix's rows in order.
    pub(super) fn project_tile(
        &mut self,
        model: &ModelFile,
        requests: &[Projection<'_>],
        tokens: usize,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        if tokens == 0
            || requests.is_empty()
            || requests.len() > MAX_MANY
            || input.len() % tokens != 0
            || input.len() / tokens > 8192
        {
            return Ok(false);
        }
        if !self.ensure_all(model, requests, scratch)? {
            return Ok(false);
        }
        let mut items = [NativeMany::EMPTY; MAX_MANY];
        let mut rows = 0;
        for (item, request) in items.iter_mut().zip(requests) {
            let allocation = &self.weights[&request.range].allocation;
            let row_count = rows_of(request)?;
            *item = NativeMany {
                weights: allocation.weights.as_ptr(),
                bytes: allocation.bytes,
                kind: request.tensor.kind,
                rows: row_count,
            };
            rows += row_count;
        }
        if output.len() != tokens * rows {
            return Ok(false);
        }
        let status = unsafe {
            nova_cuda_project_tile(
                self.context.handle.as_ptr(),
                tokens,
                items.as_ptr(),
                requests.len(),
                input.len() / tokens,
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "tile projection")?;
        self.matvecs = self
            .matvecs
            .saturating_add((requests.len() * tokens) as u64);
        Ok(true)
    }

    /// Page-lock a host allocation (unlock with `bytes` 0). Returns false if
    /// the driver refuses; uploads then stay on the slower pageable path.
    pub(super) fn host_register(&mut self, host: *mut u8, bytes: usize) -> bool {
        let status =
            unsafe { nova_cuda_host_register(self.context.handle.as_ptr(), host.cast(), bytes) };
        status == 0
    }

    /// Resident prompt tile (see `nova_cuda_resident`): 0 off, 1 on for
    /// `tokens`, 2 host streams changed.
    pub(super) fn resident(&mut self, tokens: usize, mode: i32) -> io::Result<()> {
        self.idle()?;
        let status = unsafe { nova_cuda_resident(self.context.handle.as_ptr(), tokens, mode) };
        check(status, "resident prompt tile")
    }

    /// Warp-kernel-only GEMMs (results equal the per-token matvec) while on.
    pub(super) fn exact_gemm(&mut self, on: bool) -> io::Result<()> {
        let status =
            unsafe { nova_cuda_exact_gemm(self.context.handle.as_ptr(), c_int::from(on)) };
        check(status, "exact GEMM switch")
    }

    /// Copy the resident device streams (tokens x 8192) to the host.
    pub(super) fn streams_download(&mut self, tokens: usize, streams: &mut [f32]) -> io::Result<()> {
        self.idle()?;
        if streams.len() != tokens * 8192 {
            return Err(io::Error::other("resident streams: wrong length"));
        }
        let status = unsafe {
            nova_cuda_streams_download(self.context.handle.as_ptr(), tokens, streams.as_mut_ptr())
        };
        check(status, "resident streams download")
    }

    /// streams += branch * inject on the resident device streams.
    pub(super) fn residual_tile(
        &mut self,
        tokens: usize,
        branch: &[f32],
        inject: &[f32],
    ) -> io::Result<()> {
        self.idle()?;
        if branch.len() != tokens * 2048 || inject.len() != tokens * 4 {
            return Err(io::Error::other("resident residual: wrong length"));
        }
        let status = unsafe {
            nova_cuda_residual_tile(
                self.context.handle.as_ptr(),
                tokens,
                branch.as_ptr(),
                inject.as_ptr(),
            )
        };
        check(status, "resident residual")
    }

    /// Routed experts for a prompt tile, weights streamed from host memory.
    /// `groups` lists each expert's matrices and its run of uses; `lanes[u]`
    /// is the token of use `u`. `output` is uses x 2048 in use order.
    pub(super) fn experts_tile(
        &mut self,
        tokens: usize,
        input: &[f32],
        groups: &[ExpertTileGroup],
        lanes: &[u32],
        matrix_bytes: usize,
        mix: Option<(&[f32], &[u32], usize)>,
        staged: Option<&[u32]>,
        output: &mut [f32],
    ) -> io::Result<bool> {
        self.idle()?;
        // With `mix` = (weight per slot, use index per slot, picks per token)
        // the GPU returns the rank-ordered weighted sum: tokens x 2048.
        let rows = if mix.is_some() { tokens } else { lanes.len() };
        if tokens == 0
            || groups.is_empty()
            || input.len() != tokens * 2048
            || output.len() != rows * 2048
            || mix.is_some_and(|(w, s, p)| {
                w.len() != lanes.len() || s.len() != lanes.len() || p * tokens != lanes.len()
            })
            || staged.is_some_and(|s| s.len() != groups.len())
        {
            return Ok(false);
        }
        let status = unsafe {
            nova_cuda_experts_tile(
                self.context.handle.as_ptr(),
                tokens,
                input.as_ptr(),
                groups.as_ptr(),
                groups.len(),
                lanes.as_ptr(),
                lanes.len(),
                matrix_bytes,
                output.as_mut_ptr(),
                mix.map_or(std::ptr::null(), |m| m.0.as_ptr()),
                mix.map_or(std::ptr::null(), |m| m.1.as_ptr()),
                mix.map_or(0, |m| m.2),
                staged.map_or(std::ptr::null(), <[u32]>::as_ptr),
            )
        };
        check(status, "routed expert tile")?;
        self.matvecs = self.matvecs.saturating_add(3 * lanes.len() as u64);
        Ok(true)
    }

    /// Start uploading `groups` (host matrices) into the stage area of
    /// `capacity` experts without waiting. False when it could not start.
    pub(super) fn expert_stage(&mut self, groups: &[ExpertTileGroup], capacity: usize) -> bool {
        if groups.is_empty() || groups.len() > capacity || self.idle().is_err() {
            return false;
        }
        let status = unsafe {
            nova_cuda_expert_stage(
                self.context.handle.as_ptr(),
                groups.as_ptr(),
                groups.len(),
                capacity,
            )
        };
        if status == 0 {
            self.stage_live = true;
        }
        status == 0
    }

    /// Wait until the stage uploads are done (host memory free to change).
    pub(super) fn stage_wait(&mut self, release: bool) -> io::Result<()> {
        let status =
            unsafe { nova_cuda_stage_wait(self.context.handle.as_ptr(), c_int::from(release)) };
        if release && status == 0 {
            self.stage_live = false;
        }
        check(status, "expert stage wait")
    }

    /// Sparse attention plus the Q8 output projection for a prompt tile.
    /// `keys`/`values` hold `rows` KV rows; `selection` holds 2051 slots per
    /// token, of which `counts[t]` are used.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_tile(
        &mut self,
        model: &ModelFile,
        out_proj: &Projection<'_>,
        tokens: usize,
        keys: &[f32],
        values: &[f32],
        query_gate: &[f32],
        selection: &[u32],
        counts: &[u32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        if self.attention_tile_blocked {
            return Ok(false);
        }
        self.idle()?;
        const SLOTS: usize = 2051;
        let rows = keys.len() / 512;
        if tokens == 0
            || out_proj.tensor.kind != Q8_0
            || rows_of(out_proj)? != 2048
            || rows == 0
            || keys.len() != rows * 512
            || values.len() != keys.len()
            || query_gate.len() != tokens * 8192
            || selection.len() != tokens * SLOTS
            || counts.len() != tokens
            || output.len() != tokens * 2048
        {
            return Ok(false);
        }
        if !self.ensure(model, out_proj, true, scratch)? {
            return Ok(false);
        }
        let weights = self.weights[&out_proj.range].allocation.weights.as_ptr();
        let status = unsafe {
            nova_cuda_attention_tile(
                self.context.handle.as_ptr(),
                tokens,
                rows,
                keys.as_ptr(),
                values.as_ptr(),
                query_gate.as_ptr(),
                selection.as_ptr(),
                counts.as_ptr(),
                weights.cast(),
                output.as_mut_ptr(),
            )
        };
        if status == NO_CAPACITY {
            // The workspace allocation failed before launching the tile. KV
            // rows are on the host, so the caller can finish this tile there.
            self.attention_tile_blocked = true;
            eprintln!("CUDA attention tile workspace unavailable; using CPU attention for this sequence");
            return Ok(false);
        }
        check(status, "attention tile")?;
        self.matvecs = self.matvecs.saturating_add(tokens as u64);
        Ok(true)
    }

    /// Router logits, shared-expert gate input and shared-expert output for a
    /// tile of FFN inputs. `requests` is router, shared gate input, shared
    /// gate, up and down.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ffn_tile(
        &mut self,
        model: &ModelFile,
        requests: &[Projection<'_>; 5],
        router_rows: usize,
        middle: usize,
        tokens: usize,
        input: &[f32],
        logits: &mut [f32],
        shared_gate: &mut [f32],
        shared_out: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let supported = |kind: u32| matches!(kind, F32 | BF16 | Q8_0);
        if tokens == 0
            || requests.iter().any(|r| !supported(r.tensor.kind))
            || rows_of(&requests[0])? != router_rows
            || rows_of(&requests[1])? != 1
            || rows_of(&requests[2])? != middle
            || rows_of(&requests[3])? != middle
            || rows_of(&requests[4])? != 2048
            || input.len() != tokens * 2048
            || logits.len() != tokens * router_rows
            || shared_gate.len() != tokens
            || shared_out.len() != tokens * 2048
        {
            return Ok(false);
        }
        if !self.ensure_all(model, requests, scratch)? {
            return Ok(false);
        }
        let w = |index: usize| -> *const c_void {
            self.weights[&requests[index].range].allocation.weights.as_ptr().cast()
        };
        let k = |index: usize| requests[index].tensor.kind;
        let status = unsafe {
            nova_cuda_ffn_tile(
                self.context.handle.as_ptr(),
                tokens,
                w(0),
                k(0),
                router_rows,
                w(1),
                k(1),
                w(2),
                k(2),
                w(3),
                k(3),
                w(4),
                k(4),
                middle,
                input.as_ptr(),
                logits.as_mut_ptr(),
                shared_gate.as_mut_ptr(),
                shared_out.as_mut_ptr(),
            )
        };
        check(status, "FFN router and shared expert tile")?;
        self.matvecs = self.matvecs.saturating_add(5 * tokens as u64);
        Ok(true)
    }

    /// A DeltaNet layer's attention side plus its FFN mixer for a prompt tile.
    /// `streams` (tokens x 8192) is updated in place; `hidden` (tokens x 2048)
    /// and `inject` (tokens x 4) receive the FFN mixer outputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delta_tile(
        &mut self,
        model: &ModelFile,
        attn_mixer: &[Projection<'_>; 3],
        delta: &[Projection<'_>; 7],
        ffn_mixer: &[Projection<'_>; 3],
        block: u32,
        cursor: usize,
        tokens: usize,
        eps: f32,
        streams: &mut [f32],
        hidden: &mut [f32],
        inject: &mut [f32],
        scratch: &mut Vec<u8>,
        verify: bool,
    ) -> io::Result<bool> {
        self.idle()?;
        let mixer_kinds = [F32, BF16, BF16];
        let delta_kinds = [Q8_0, BF16, F32, F32, F32, F32, Q8_0];
        if tokens == 0
            || attn_mixer.iter().chain(ffn_mixer).zip(mixer_kinds.iter().cycle()).any(|(r, &k)| r.tensor.kind != k)
            || delta.iter().zip(delta_kinds).any(|(r, k)| r.tensor.kind != k)
            || streams.len() != tokens * 8192
            || hidden.len() != tokens * 2048
            || inject.len() != tokens * 4
            || rows_of(&attn_mixer[1])? != 260
            || rows_of(&ffn_mixer[1])? != 260
        {
            return Ok(false);
        }
        if !self.ensure_all(model, attn_mixer, scratch)?
            || !self.ensure_all(model, delta, scratch)?
            || !self.ensure_all(model, ffn_mixer, scratch)?
        {
            return Ok(false);
        }
        let Some(state) = self.delta_state(block)? else {
            return Ok(false);
        };
        let a = |index: usize| self.weights[&attn_mixer[index].range].allocation.weights.as_ptr();
        let d = |index: usize| self.weights[&delta[index].range].allocation.weights.as_ptr();
        let f = |index: usize| self.weights[&ffn_mixer[index].range].allocation.weights.as_ptr();
        if verify {
            let Some(journal) = self.journals.get(&block) else { return Ok(false); };
            check(unsafe { nova_cuda_delta_journal(self.context.handle.as_ptr(), journal.weights.as_ptr().cast()) }, "DeltaNet journal")?;
            check(unsafe { nova_cuda_exact_gemm(self.context.handle.as_ptr(), 1) }, "exact GEMM")?;
        }
        let status = unsafe {
            nova_cuda_delta_tile(
                self.context.handle.as_ptr(),
                tokens,
                a(0).cast(),
                a(1).cast(),
                a(2).cast(),
                state.cast(),
                cursor as u32,
                d(0).cast(),
                d(1).cast(),
                d(2).cast(),
                d(3).cast(),
                d(4).cast(),
                d(5).cast(),
                d(6).cast(),
                f(0).cast(),
                f(1).cast(),
                f(2).cast(),
                eps,
                streams.as_mut_ptr(),
                hidden.as_mut_ptr(),
                inject.as_mut_ptr(),
            )
        };
        if verify {
            // Restore the ordinary prompt GEMM policy even on a failed tile.
            check(unsafe { nova_cuda_exact_gemm(self.context.handle.as_ptr(), 0) }, "restore GEMM policy")?;
        }
        check(status, "DeltaNet tile")?;
        self.matvecs = self.matvecs.saturating_add(6 * tokens as u64);
        Ok(true)
    }

    /// Mixer followed by projections of its hidden output, in one round trip.
    /// `output` receives hidden (2048), inject (4) and the projections.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_many(
        &mut self,
        model: &ModelFile,
        mixer: &[Projection<'_>; 3],
        down_rows: usize,
        eps: f32,
        requests: &[Projection<'_>],
        streams: &[f32],
        output: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        let mixer_kinds = [F32, BF16, BF16];
        if mixer.iter().zip(mixer_kinds).any(|(r, k)| r.tensor.kind != k)
            || requests.len() > MAX_MANY
            || streams.len() != 8192
        {
            return Ok(false);
        }
        if !self.ensure_all(model, mixer, scratch)? || !self.ensure_all(model, requests, scratch)? {
            return Ok(false);
        }
        let mut items = [NativeMany::EMPTY; MAX_MANY];
        let mut rows = 2048 + 4;
        for (item, request) in items.iter_mut().zip(requests) {
            let allocation = &self.weights[&request.range].allocation;
            let count = rows_of(request)?;
            *item = NativeMany {
                weights: allocation.weights.as_ptr(),
                bytes: allocation.bytes,
                kind: request.tensor.kind,
                rows: count,
            };
            rows += count;
        }
        if output.len() != rows {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "fused mixer output length"));
        }
        let m = |index: usize| self.weights[&mixer[index].range].allocation.weights.as_ptr();
        let status = unsafe {
            nova_cuda_mixer_many(
                self.context.handle.as_ptr(),
                m(0).cast(),
                m(1).cast(),
                down_rows,
                m(2).cast(),
                eps,
                items.as_ptr(),
                requests.len(),
                streams.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "mixer and projections")?;
        self.matvecs = self.matvecs.saturating_add(2 + requests.len() as u64);
        Ok(true)
    }

    /// Hyper-connection mixer on the GPU. Returns false when its weights
    /// cannot be resident.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer(
        &mut self,
        model: &ModelFile,
        [norm, down, up]: [Projection<'_>; 3],
        down_rows: usize,
        eps: f32,
        streams: &[f32],
        hidden: &mut [f32],
        inject: &mut [f32],
        scratch: &mut Vec<u8>,
    ) -> io::Result<bool> {
        self.idle()?;
        if norm.tensor.kind != F32 || down.tensor.kind != BF16 || up.tensor.kind != BF16 {
            return Ok(false);
        }
        for request in [&norm, &down, &up] {
            if !self.ensure(model, request, true, scratch)? {
                return Ok(false);
            }
        }
        if streams.len() != 4 * hidden.len() || inject.len() < 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "mixer buffers"));
        }
        let pointer = |range: &FileRange| self.weights[range].allocation.weights.as_ptr();
        let status = unsafe {
            nova_cuda_mixer(
                self.context.handle.as_ptr(),
                pointer(&norm.range).cast(),
                pointer(&down.range).cast(),
                down_rows,
                pointer(&up.range).cast(),
                eps,
                streams.as_ptr(),
                hidden.as_mut_ptr(),
                inject.as_mut_ptr(),
            )
        };
        check(status, "hyper-connection mixer")?;
        self.matvecs = self.matvecs.saturating_add(2);
        Ok(true)
    }

    /// Run only fully resident Q8_0 experts. Outputs are compacted in request
    /// order, and the mask identifies which requests produced output rows.
    pub(super) fn project_resident_experts(
        &mut self,
        indices: &[usize],
        ranges_for: impl Fn(usize) -> io::Result<[FileRange; 3]>,
        middle: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<u8> {
        self.idle()?;
        if indices.is_empty() {
            return Ok(0);
        }
        if indices.len() > MAX_EXPERT_BATCH
            || input.is_empty()
            || middle == 0
            || input.len() > output.len() / indices.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid CUDA expert batch",
            ));
        }

        let mut batch = [NativeExpert::EMPTY; MAX_EXPERT_BATCH];
        let mut hits = [None; MAX_EXPERT_BATCH];
        let mut count = 0;
        let mut mask = 0_u8;
        for (slot, &expert) in indices.iter().enumerate() {
            let ranges @ [gate, up, down] = ranges_for(expert)?;
            let (Some(gate), Some(up), Some(down)) = (
                self.weights.get(&gate),
                self.weights.get(&up),
                self.weights.get(&down),
            ) else {
                continue;
            };
            batch[count] = NativeExpert::new(&gate.allocation, &up.allocation, &down.allocation);
            hits[count] = Some(ranges);
            count += 1;
            mask |= 1_u8 << slot;
        }
        if count > 0 {
            // SAFETY: all descriptors borrow live allocations from this
            // backend. No cache entry is modified until the stream finishes.
            unsafe { self.context.experts(&batch[..count], middle, input, output)? };
            self.matvecs = self.matvecs.saturating_add(3 * count as u64);
            for ranges in hits.into_iter().flatten() {
                for range in ranges {
                    self.record_routed_hit(range);
                }
            }
        }
        Ok(mask)
    }

    /// A routed miss computes on CPU. A repeated range can be promoted from
    /// those same bytes for later tokens, without a second file read.
    pub(super) fn promote_after_cpu(&mut self, range: FileRange, bytes: &[u8]) -> io::Result<()> {
        self.idle()?;
        if range.len() != bytes.len()
            || bytes.len() > self.limits[WeightClass::Routed as usize]
            || self.weights.contains_key(&range)
        {
            return Ok(());
        }
        let previous = self.last_seen.insert(range, self.token);
        if !previous
            .is_some_and(|last| (1..=ROUTED_REUSE_WINDOW).contains(&self.token.wrapping_sub(last)))
            || bytes.len() > self.routed_upload_left
        {
            return Ok(());
        }
        let weights = self.allocate(WeightClass::Routed, bytes.len())?;
        let Some(weights) = weights.or_else(|| self.recycle_routed(bytes.len())) else {
            return Ok(());
        };
        self.context.upload(&weights, 0, bytes)?;
        self.routed_upload_left -= bytes.len();
        self.routed_promotions = self.routed_promotions.saturating_add(1);
        self.last_seen.remove(&range);
        self.insert(WeightClass::Routed, range, weights);
        Ok(())
    }

    /// Move an expert that RAM is evicting into VRAM (NOVA_VRAM_VICTIM).
    /// Bypasses the reuse window; uses the same per-token upload allowance.
    /// Returns true when all three matrices are resident afterwards.
    pub(super) fn victim_upload(&mut self, ranges: &[FileRange; 3], bytes: [&[u8]; 3]) -> io::Result<bool> {
        self.idle()?;
        if self.has_expert(ranges) {
            return Ok(true);
        }
        if self.group_cache {
            let Some(buffers) = self.reserve_expert(ranges, bytes)? else {
                return Ok(false);
            };
            for ((range, bytes), weights) in ranges.iter().zip(bytes).zip(buffers) {
                self.context.upload(&weights, 0, bytes)?;
                self.insert_routed(*range, weights, self.token);
            }
            self.commit_expert(ranges);
            return Ok(true);
        }
        let total: usize = bytes.iter().map(|b| b.len()).sum();
        if total > self.routed_upload_left || total > self.limits[WeightClass::Routed as usize] {
            return Ok(false);
        }
        for (range, bytes) in ranges.iter().zip(bytes) {
            if range.len() != bytes.len() {
                return Ok(false);
            }
            if self.weights.contains_key(range) {
                continue;
            }
            let weights = self.allocate(WeightClass::Routed, bytes.len())?;
            let Some(weights) = weights.or_else(|| self.recycle_routed(bytes.len())) else {
                return Ok(false);
            };
            self.context.upload(&weights, 0, bytes)?;
            self.routed_upload_left -= bytes.len();
            self.routed_promotions = self.routed_promotions.saturating_add(1);
            self.last_seen.remove(range);
            self.insert(WeightClass::Routed, *range, weights);
        }
        Ok(true)
    }

    /// `victim_upload` whose copies from page-locked RAM run on their own
    /// stream. Allocation, eviction and accounting happen here exactly as in
    /// `victim_upload`; the matrices become visible in `finish_uploads`, and
    /// the host bytes must stay untouched until then.
    pub(super) fn victim_upload_async(
        &mut self,
        ranges: &[FileRange; 3],
        bytes: [&[u8]; 3],
    ) -> io::Result<super::VictimUpload> {
        if !self.async_victim {
            return Ok(if self.victim_upload(ranges, bytes)? {
                super::VictimUpload::Resident
            } else {
                super::VictimUpload::Rejected
            });
        }
        self.idle()?;
        if self.has_expert(ranges) {
            return Ok(super::VictimUpload::Resident);
        }
        if self.group_cache {
            // All three buffers are reserved before any copy starts, so an
            // expert is either fully queued or not touched at all.
            let Some(buffers) = self.reserve_expert(ranges, bytes)? else {
                return Ok(super::VictimUpload::Rejected);
            };
            let mut queued = false;
            for ((range, bytes), weights) in ranges.iter().zip(bytes).zip(buffers) {
                if self.context.upload_async(&weights, bytes)? {
                    self.in_flight.push((*range, weights, self.token));
                    queued = true;
                } else {
                    self.context.upload(&weights, 0, bytes)?;
                    self.insert_routed(*range, weights, self.token);
                }
            }
            self.commit_expert(ranges);
            return Ok(if queued { super::VictimUpload::Queued } else { super::VictimUpload::Resident });
        }
        let total: usize = bytes.iter().map(|b| b.len()).sum();
        if total > self.routed_upload_left || total > self.limits[WeightClass::Routed as usize] {
            return Ok(super::VictimUpload::Rejected);
        }
        let mut queued = false;
        for (range, bytes) in ranges.iter().zip(bytes) {
            if range.len() != bytes.len() {
                return Ok(if queued { super::VictimUpload::Partial } else { super::VictimUpload::Rejected });
            }
            if self.weights.contains_key(range) {
                continue;
            }
            let weights = self.allocate(WeightClass::Routed, bytes.len())?;
            let Some(weights) = weights.or_else(|| self.recycle_routed(bytes.len())) else {
                if queued {
                    self.partial_uploads += 1;
                }
                return Ok(if queued { super::VictimUpload::Partial } else { super::VictimUpload::Rejected });
            };
            self.routed_upload_left -= bytes.len();
            self.routed_promotions = self.routed_promotions.saturating_add(1);
            self.last_seen.remove(range);
            if self.context.upload_async(&weights, bytes)? {
                self.resident[WeightClass::Routed as usize] += range.len();
                self.in_flight.push((*range, weights, self.token));
                queued = true;
            } else {
                self.context.upload(&weights, 0, bytes)?;
                self.insert(WeightClass::Routed, *range, weights);
            }
        }
        Ok(if queued { super::VictimUpload::Queued } else { super::VictimUpload::Resident })
    }

    /// Hot placement: move every matrix of a resident expert into the spare
    /// list (its VRAM is reused by the next upload). Only called between
    /// layers, after the GPU work that read it has been waited for.
    pub(super) fn evict_expert(&mut self, ranges: &[FileRange; 3]) -> bool {
        if !self.group_cache || !self.has_expert(ranges) {
            return false;
        }
        let buffers = self.detach_expert(ranges[0]);
        if buffers.is_empty() {
            return false;
        }
        self.evicted_experts += 1;
        self.spare.extend(buffers);
        true
    }

    /// Wait for queued victim uploads and make them resident.
    pub(super) fn finish_uploads(&mut self) -> io::Result<()> {
        if self.in_flight.is_empty() {
            return Ok(());
        }
        self.context.upload_wait()?;
        for (range, allocation, token) in std::mem::take(&mut self.in_flight) {
            self.routed_lru.insert((token, range));
            self.weights.insert(
                range,
                Resident {
                    allocation,
                    routed_at: Some(token),
                },
            );
        }
        Ok(())
    }

    /// Promote all three matrices of an expert, or none when the per-token
    /// upload allowance cannot cover them.
    pub(super) fn promote_expert(&mut self, ranges: &[FileRange; 3], bytes: [&[u8]; 3]) -> io::Result<()> {
        let total: usize = bytes.iter().map(|b| b.len()).sum();
        if total > self.routed_upload_left && !self.has_expert(ranges) {
            for range in ranges {
                self.last_seen.insert(*range, self.token);
            }
            return Ok(());
        }
        for (range, bytes) in ranges.iter().zip(bytes) {
            self.promote_after_cpu(*range, bytes)?;
        }
        Ok(())
    }

    /// Reserve VRAM buffers for every matrix of an expert that is going to
    /// VRAM: spare buffers first, then new allocations, then the buffers of
    /// whole least-recently-used experts. Returned buffers are counted in
    /// `resident[Routed]`. None (and nothing changed but spares) if the
    /// expert does not fit or exceeds this token's upload allowance.
    fn reserve_expert(&mut self, ranges: &[FileRange; 3], bytes: [&[u8]; 3]) -> io::Result<Option<Vec<Allocation>>> {
        let total: usize = bytes.iter().map(|b| b.len()).sum();
        if total > self.routed_upload_left
            || total > self.limits[WeightClass::Routed as usize]
            || ranges.iter().zip(bytes).any(|(range, bytes)| range.len() != bytes.len())
        {
            return Ok(None);
        }
        // Partly resident matrices of this expert (left by older code paths)
        // are released first; the whole expert is uploaded again.
        for range in ranges {
            if let Some(entry) = self.weights.remove(range) {
                if let Some(token) = entry.routed_at {
                    self.routed_lru.remove(&(token, *range));
                }
                self.groups.remove(range);
                self.spare.push(entry.allocation);
            }
        }
        let mut buffers: Vec<Allocation> = Vec::with_capacity(3);
        for bytes in bytes.iter().map(|b| b.len()) {
            loop {
                if let Some(index) = self.spare.iter().position(|a| a.bytes == bytes) {
                    buffers.push(self.spare.swap_remove(index));
                    break;
                }
                if let Some(allocation) = self.allocate(WeightClass::Routed, bytes)? {
                    self.resident[WeightClass::Routed as usize] += bytes;
                    buffers.push(allocation);
                    break;
                }
                if !self.evict_lru_expert() {
                    self.spare.append(&mut buffers);
                    return Ok(None);
                }
            }
        }
        self.routed_upload_left -= total;
        self.routed_promotions = self.routed_promotions.saturating_add(3);
        for range in ranges {
            self.last_seen.remove(range);
        }
        Ok(Some(buffers))
    }

    fn commit_expert(&mut self, ranges: &[FileRange; 3]) {
        for range in ranges {
            self.groups.insert(*range, *ranges);
        }
    }

    /// A routed matrix whose buffer is already counted in `resident`.
    fn insert_routed(&mut self, range: FileRange, weights: Allocation, token: u64) {
        self.routed_lru.insert((token, range));
        self.weights.insert(
            range,
            Resident {
                allocation: weights,
                routed_at: Some(token),
            },
        );
    }

    /// Remove every resident matrix of the expert `range` belongs to (or
    /// just `range` if it has no recorded expert) and return the buffers;
    /// they stay counted in `resident` until the caller says otherwise.
    fn detach_expert(&mut self, range: FileRange) -> Vec<Allocation> {
        let members = self.groups.get(&range).copied();
        let members: Vec<FileRange> = members.map_or_else(|| vec![range], |group| group.to_vec());
        let mut buffers = Vec::with_capacity(3);
        for member in members {
            if let Some(entry) = self.weights.remove(&member) {
                if let Some(token) = entry.routed_at {
                    self.routed_lru.remove(&(token, member));
                }
                self.groups.remove(&member);
                buffers.push(entry.allocation);
            }
        }
        if buffers.is_empty() {
            // Stale LRU entry: drop it so the loop that called us advances.
            if let Some(&(token, head)) = self.routed_lru.first() {
                if head == range {
                    self.routed_lru.remove(&(token, head));
                }
            }
        }
        buffers
    }

    /// Evict the least recently used expert (all its matrices) into the
    /// spare list. False when nothing is old enough to evict.
    fn evict_lru_expert(&mut self) -> bool {
        if self.hot_placement {
            return false;
        }
        let Some(&(last, range)) = self.routed_lru.first() else {
            return false;
        };
        if self.token.saturating_sub(last) < ROUTED_EVICT_MIN_AGE {
            return false;
        }
        let buffers = self.detach_expert(range);
        if !buffers.is_empty() {
            self.evicted_experts += 1;
        }
        self.spare.extend(buffers);
        true
    }

    fn can_allocate(&self, class: WeightClass, bytes: usize) -> bool {
        let slot = class as usize;
        self.accepting_weights && bytes <= self.limits[slot] - self.resident[slot]
    }

    fn allocate(&mut self, class: WeightClass, bytes: usize) -> io::Result<Option<Allocation>> {
        if !self.can_allocate(class, bytes) {
            return Ok(None);
        }
        if class != WeightClass::Routed && self.prefill_open && test_refusal() {
            self.accepting_weights = false;
            eprintln!("test hook: refused a {} KiB weight allocation during a prompt", bytes / 1024);
            return Ok(None);
        }
        let allocation = if let Some((stride, slots)) = slab_shape(bytes).filter(|_| self.slabs_on) {
            match SlabPool::take(&self.slabs, bytes, stride) {
                Some(allocation) => Some(allocation),
                None => match self.context.allocate(stride * slots)? {
                    Some(base) => {
                        self.slabs.lock().unwrap().add_chunk(stride, base, slots);
                        SlabPool::take(&self.slabs, bytes, stride)
                    }
                    None => None,
                },
            }
        } else {
            self.context.allocate(bytes)?
        };
        if allocation.is_none() {
            // External VRAM use can change during a sequence. Keep existing
            // residents and pause new allocations; `check_room` resumes them.
            self.accepting_weights = false;
            self.vram_refusals += 1;
            let n = self.vram_refusals;
            if n.is_power_of_two() || n % 64 == 0 {
            eprintln!(
                "cuda vram: allocation of {} KiB refused at token {} (driver free {} MiB, refusal #{n}); resident output {} / fixed {} / routed {} MiB (limits {} / {} / {} MiB); new allocations paused (VRAM reserve {} MiB)",
                bytes / 1024, self.token, self.mem_free().unwrap_or(0) / MIB,
                self.resident[0] / MIB, self.resident[1] / MIB, self.resident[2] / MIB,
                self.limits[0] / MIB, self.limits[1] / MIB, self.limits[2] / MIB,
                self.reserve_bytes / MIB
            );
            }
        }
        Ok(allocation)
    }

    fn insert(&mut self, class: WeightClass, range: FileRange, weights: Allocation) {
        let routed_at = (class == WeightClass::Routed).then_some(self.token);
        if let Some(token) = routed_at {
            self.routed_lru.insert((token, range));
        }
        self.weights.insert(
            range,
            Resident {
                allocation: weights,
                routed_at,
            },
        );
        self.resident[class as usize] += range.len();
    }

    fn record_routed_hit(&mut self, range: FileRange) {
        let Some(last) = self
            .weights
            .get_mut(&range)
            .and_then(|entry| entry.routed_at.as_mut())
        else {
            return;
        };
        if *last != self.token {
            self.routed_lru.remove(&(*last, range));
            *last = self.token;
            self.routed_lru.insert((self.token, range));
        }
        self.routed_hits = self.routed_hits.saturating_add(1);
    }

    fn recycle_routed(&mut self, bytes: usize) -> Option<Allocation> {
        if self.group_cache {
            // Reuse a spare buffer, or evict a whole expert into the spares.
            loop {
                if let Some(index) = self.spare.iter().position(|a| a.bytes == bytes) {
                    let allocation = self.spare.swap_remove(index);
                    // The caller's `insert` counts it again.
                    self.resident[WeightClass::Routed as usize] -= bytes;
                    return Some(allocation);
                }
                if !self.evict_lru_expert() {
                    return None;
                }
            }
        }
        // Routed matrices in this profile all share one byte size. Fixed
        // matrices never enter this index and are never candidates.
        let (last, range) = self.routed_lru.first().copied()?;
        if self.token.saturating_sub(last) < ROUTED_EVICT_MIN_AGE || range.len() != bytes {
            return None;
        }
        self.routed_lru.remove(&(last, range));
        let entry = self
            .weights
            .remove(&range)
            .expect("routed LRU entry owns a buffer");
        self.resident[WeightClass::Routed as usize] -= bytes;
        Some(entry.allocation)
    }
}

struct Context {
    handle: NonNull<c_void>,
    device: c_int,
}

impl Context {
    fn new(options: CudaOptions, max_columns: usize, max_rows: usize) -> io::Result<(Self, usize)> {
        let mut handle = ptr::null_mut();
        let mut room = 0;
        let status = unsafe {
            nova_cuda_create(
                options.device,
                max_columns,
                max_rows,
                CHUNK_BYTES,
                options.reserve_bytes,
                &mut handle,
                &mut room,
            )
        };
        check(status, "initialize")?;
        let handle =
            NonNull::new(handle).ok_or_else(|| io::Error::other("missing CUDA workspace"))?;
        Ok((
            Self {
                handle,
                device: options.device,
            },
            room,
        ))
    }

    fn allocate(&mut self, bytes: usize) -> io::Result<Option<Allocation>> {
        let mut weights = ptr::null_mut();
        let status = unsafe { nova_cuda_allocate(self.handle.as_ptr(), bytes, &mut weights) };
        if status == NO_CAPACITY {
            return Ok(None);
        }
        check(status, "allocate weights")?;
        let weights =
            NonNull::new(weights).ok_or_else(|| io::Error::other("missing CUDA allocation"))?;
        Ok(Some(Allocation {
            weights,
            bytes,
            device: self.device,
            slot: None,
        }))
    }

    /// Queue a whole-allocation upload straight from page-locked memory.
    /// False (nothing queued) when `source` is pageable.
    fn upload_async(&mut self, target: &Allocation, source: &[u8]) -> io::Result<bool> {
        let status = unsafe {
            nova_cuda_upload_async(
                self.handle.as_ptr(),
                target.weights.as_ptr(),
                target.bytes,
                0,
                source.as_ptr().cast(),
                source.len(),
            )
        };
        if status == NO_CAPACITY {
            return Ok(false);
        }
        check(status, "queue weight upload")?;
        Ok(true)
    }

    fn upload_wait(&mut self) -> io::Result<()> {
        check(unsafe { nova_cuda_upload_wait(self.handle.as_ptr()) }, "wait for weight uploads")
    }

    fn upload(&mut self, target: &Allocation, at: usize, source: &[u8]) -> io::Result<()> {
        // The FFI validates the range and finishes the stream before returning.
        let status = unsafe {
            nova_cuda_upload(
                self.handle.as_ptr(),
                target.weights.as_ptr(),
                target.bytes,
                at,
                source.as_ptr().cast(),
                source.len(),
            )
        };
        check(status, "upload weights")
    }

    fn matvec(
        &mut self,
        weights: &Allocation,
        kind: u32,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        // Both slices remain live for the complete, synchronous FFI call.
        let status = unsafe {
            nova_cuda_matvec(
                self.handle.as_ptr(),
                weights.weights.as_ptr(),
                weights.bytes,
                kind,
                input.len(),
                output.len(),
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "matrix-vector multiply")
    }

    // The CUDA pointers in weights must remain live until this call returns.
    unsafe fn experts(
        &mut self,
        weights: &[NativeExpert],
        middle: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        if weights
            .len()
            .checked_mul(input.len())
            .is_none_or(|len| len > output.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "short CUDA expert output buffer",
            ));
        }
        let status = unsafe {
            nova_cuda_experts_q8(
                self.handle.as_ptr(),
                weights.as_ptr(),
                weights.len(),
                input.len(),
                middle,
                input.len(),
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        check(status, "Q8 expert batch")
    }
}

impl Context {
    // The CUDA pointers in weights must remain live until `experts_wait` returns.
    unsafe fn experts_launch(
        &mut self,
        weights: &[NativeExpert],
        middle: usize,
        input: &[f32],
    ) -> io::Result<()> {
        let status = unsafe {
            nova_cuda_experts_q8_launch(
                self.handle.as_ptr(),
                weights.as_ptr(),
                weights.len(),
                input.len(),
                middle,
                input.len(),
                input.as_ptr(),
            )
        };
        check(status, "Q8 expert launch")
    }

    fn experts_wait(&mut self, count: usize, rows: usize, output: &mut [f32]) -> io::Result<()> {
        if count.checked_mul(rows).is_none_or(|len| len > output.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "short CUDA expert output buffer",
            ));
        }
        let status = unsafe {
            nova_cuda_experts_q8_wait(self.handle.as_ptr(), count, rows, output.as_mut_ptr())
        };
        check(status, "Q8 expert batch")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { nova_cuda_destroy(self.handle.as_ptr()) };
    }
}

struct Allocation {
    weights: NonNull<c_void>,
    bytes: usize,
    device: c_int,
    /// Set when this is a slot of a slab chunk: dropping it returns the slot.
    slot: Option<SlabSlot>,
}

struct SlabSlot {
    pool: Arc<Mutex<SlabPool>>,
    stride: usize,
    chunk: usize,
    index: u32,
}

// The driver rounds every cudaMalloc to 2 MiB pages on this platform, so a
// 1.0625 MiB expert matrix used 2 MiB of VRAM (measured: 551 MiB of routed
// experts took 1036 MiB). Sizes that would waste more than 1/16 are carved
// from ~32 MiB chunks instead; a chunk goes back to the driver once all of
// its slots are free (`SlabPool::trim`).
const SLAB_PAGE: usize = 2 * MIB;
const SLAB_CHUNK: usize = 32 * MIB;
const SLAB_MAX_SLOTS: usize = 1024;

#[derive(Default)]
struct SlabPool {
    classes: BTreeMap<usize, SlabClass>,
}

#[derive(Default)]
struct SlabClass {
    chunks: Vec<Option<SlabChunk>>,
}

struct SlabChunk {
    base: Allocation,
    slots: u32,
    next: u32,
    free: Vec<u32>,
}

impl SlabChunk {
    fn used(&self) -> u32 {
        self.next - self.free.len() as u32
    }
}

/// Slot stride and slots per chunk for `bytes`, or None when a plain
/// allocation wastes little.
fn slab_shape(bytes: usize) -> Option<(usize, usize)> {
    if bytes == 0 || bytes >= SLAB_CHUNK {
        return None;
    }
    let waste = bytes.next_multiple_of(SLAB_PAGE) - bytes;
    if waste * 16 <= bytes {
        return None;
    }
    let stride = bytes.next_multiple_of(256);
    Some((stride, (SLAB_CHUNK / stride).clamp(1, SLAB_MAX_SLOTS)))
}

impl SlabPool {
    fn take(pool: &Arc<Mutex<Self>>, bytes: usize, stride: usize) -> Option<Allocation> {
        let mut guard = pool.lock().unwrap();
        let class = guard.classes.get_mut(&stride)?;
        for (chunk_index, chunk) in class.chunks.iter_mut().enumerate() {
            let Some(chunk) = chunk else { continue };
            let index = if let Some(index) = chunk.free.pop() {
                index
            } else if chunk.next < chunk.slots {
                chunk.next += 1;
                chunk.next - 1
            } else {
                continue;
            };
            let address = unsafe { chunk.base.weights.as_ptr().cast::<u8>().add(index as usize * stride) };
            return Some(Allocation {
                weights: NonNull::new(address.cast()).unwrap(),
                bytes,
                device: chunk.base.device,
                slot: Some(SlabSlot { pool: Arc::clone(pool), stride, chunk: chunk_index, index }),
            });
        }
        None
    }

    fn add_chunk(&mut self, stride: usize, base: Allocation, slots: usize) {
        let class = self.classes.entry(stride).or_default();
        let chunk = SlabChunk { base, slots: slots as u32, next: 0, free: Vec::new() };
        if let Some(hole) = class.chunks.iter_mut().find(|chunk| chunk.is_none()) {
            *hole = Some(chunk);
        } else {
            class.chunks.push(Some(chunk));
        }
    }

    /// Detach every chunk with no slot in use; the caller drops them
    /// (outside the lock), which frees their VRAM.
    fn trim(&mut self) -> Vec<Allocation> {
        let mut freed = Vec::new();
        for class in self.classes.values_mut() {
            for chunk in &mut class.chunks {
                if chunk.as_ref().is_some_and(|chunk| chunk.used() == 0) {
                    freed.push(chunk.take().unwrap().base);
                }
            }
        }
        freed
    }

    /// (chunks, bytes reserved from the driver, bytes handed out)
    fn usage(&self) -> (usize, usize, usize) {
        let mut totals = (0, 0, 0);
        for (&stride, class) in &self.classes {
            for chunk in class.chunks.iter().flatten() {
                totals.0 += 1;
                totals.1 += chunk.base.bytes;
                totals.2 += chunk.used() as usize * stride;
            }
        }
        totals
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct NativeExpert {
    gate: *const c_void,
    up: *const c_void,
    down: *const c_void,
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
}

impl NativeExpert {
    const EMPTY: Self = Self {
        gate: ptr::null(),
        up: ptr::null(),
        down: ptr::null(),
        gate_bytes: 0,
        up_bytes: 0,
        down_bytes: 0,
    };

    fn new(gate: &Allocation, up: &Allocation, down: &Allocation) -> Self {
        Self {
            gate: gate.weights.as_ptr(),
            up: up.weights.as_ptr(),
            down: down.weights.as_ptr(),
            gate_bytes: gate.bytes,
            up_bytes: up.bytes,
            down_bytes: down.bytes,
        }
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut pool = slot.pool.lock().unwrap();
            if let Some(Some(chunk)) = pool
                .classes
                .get_mut(&slot.stride)
                .and_then(|class| class.chunks.get_mut(slot.chunk))
            {
                chunk.free.push(slot.index);
            }
            return;
        }
        unsafe { nova_cuda_free(self.device, self.weights.as_ptr()) };
    }
}

fn check(status: c_int, operation: &str) -> io::Result<()> {
    if status == 0 {
        return Ok(());
    }
    if status == NO_CAPACITY {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("CUDA {operation}: insufficient VRAM"),
        ));
    }
    let message = unsafe {
        let raw = nova_cuda_error_string(status);
        if raw.is_null() {
            "unknown CUDA error".into()
        } else {
            CStr::from_ptr(raw).to_string_lossy()
        }
    };
    Err(io::Error::other(format!(
        "CUDA {operation}: {message} ({status})"
    )))
}

unsafe extern "C" {
    fn nova_cuda_delta_journal_bytes() -> usize;
    fn nova_cuda_dflash_model_bytes() -> usize;
    fn nova_cuda_dflash_commit(handle: *mut c_void, model: *const NativeDFlash, taps: *const f32, count: usize, pos0: usize) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_dflash_draft(handle: *mut c_void, model: *const NativeDFlash, embeds: *const f32, rows: usize, pos0: usize, lo_min: usize, normed: *mut f32, selector: *mut f32) -> c_int;
    fn nova_cuda_tile_hidden(handle: *mut c_void, tokens: usize, first: usize, count: usize, out: *mut f32) -> c_int;
    fn nova_cuda_mixer_hidden(handle: *mut c_void, out: *mut f32) -> c_int;
    fn nova_cuda_delta_journal(handle: *mut std::ffi::c_void, journal: *mut f32) -> i32;
    fn nova_cuda_delta_replay(handle: *mut std::ffi::c_void, tokens: usize, state: *mut f32,
        cursor: u32, journal: *const f32, conv: *const f32, a: *const f32,
        dt: *const f32, norm: *const f32, eps: f32) -> i32;

    fn nova_cuda_create(
        device: c_int,
        max_columns: usize,
        max_rows: usize,
        max_upload: usize,
        reserve: usize,
        handle: *mut *mut c_void,
        room: *mut usize,
    ) -> c_int;
    fn nova_cuda_destroy(handle: *mut c_void);
    fn nova_cuda_allocate(handle: *mut c_void, bytes: usize, weights: *mut *mut c_void) -> c_int;
    fn nova_cuda_free(device: c_int, weights: *mut c_void);
    fn nova_cuda_upload(
        handle: *mut c_void,
        weights: *mut c_void,
        capacity: usize,
        at: usize,
        host: *const c_void,
        bytes: usize,
    ) -> c_int;
    fn nova_cuda_upload_async(
        handle: *mut c_void,
        weights: *mut c_void,
        capacity: usize,
        at: usize,
        host: *const c_void,
        bytes: usize,
    ) -> c_int;
    fn nova_cuda_upload_wait(handle: *mut c_void) -> c_int;
    fn nova_cuda_attention_bytes() -> usize;
    fn nova_cuda_attention(
        handle: *mut c_void,
        scratch: *mut f32,
        scratch_bytes: usize,
        rows: u32,
        packed: *const f32,
        query_gate: *const f32,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_matvec(
        handle: *mut c_void,
        weights: *const c_void,
        capacity: usize,
        kind: u32,
        columns: usize,
        rows: usize,
        input: *const f32,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_experts_q8(
        handle: *mut c_void,
        weights: *const NativeExpert,
        count: usize,
        columns: usize,
        middle: usize,
        rows: usize,
        input: *const f32,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_experts_q8_launch(
        handle: *mut c_void,
        weights: *const NativeExpert,
        count: usize,
        columns: usize,
        middle: usize,
        rows: usize,
        input: *const f32,
    ) -> c_int;
    fn nova_cuda_experts_q8_wait(
        handle: *mut c_void,
        count: usize,
        rows: usize,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_experts_lanes_launch(
        handle: *mut c_void,
        weights: *const NativeExpert,
        lane_of: *const u32,
        count: usize,
        lanes: usize,
        columns: usize,
        middle: usize,
        rows: usize,
        inputs: *const f32,
    ) -> c_int;
    fn nova_cuda_experts_lanes_wait(
        handle: *mut c_void,
        count: usize,
        lanes: usize,
        columns: usize,
        middle: usize,
        rows: usize,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_device_copy(handle: *mut c_void, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn nova_cuda_matvec_lanes(
        handle: *mut c_void,
        weights: *const c_void,
        capacity: usize,
        kind: u32,
        columns: usize,
        rows: usize,
        lanes: usize,
        inputs: *const f32,
        outputs: *mut f32,
    ) -> c_int;
    fn nova_cuda_matvec_many(
        handle: *mut c_void,
        items: *const NativeMany,
        count: usize,
        columns: usize,
        input: *const f32,
        output: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_mixer(
        handle: *mut c_void,
        gamma: *const f32,
        down: *const u16,
        down_rows: usize,
        up: *const u16,
        eps: f32,
        streams: *const f32,
        hidden: *mut f32,
        inject: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_mixer_delta(
        handle: *mut c_void,
        gamma: *const f32,
        down: *const u16,
        down_rows: usize,
        up: *const u16,
        state: *mut f32,
        cursor: u32,
        qkv_gate: *const u8,
        beta_alpha: *const u16,
        conv_kernel: *const f32,
        ssm_a: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        ssm_out: *const u8,
        eps: f32,
        streams: *const f32,
        output: *mut f32,
        inject: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_mixer_tile(
        handle: *mut c_void,
        tokens: usize,
        gamma: *const f32,
        down: *const u16,
        down_rows: usize,
        up: *const u16,
        eps: f32,
        streams: *const f32,
        hidden: *mut f32,
        inject: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_ffn_tile(
        handle: *mut c_void,
        tokens: usize,
        router: *const c_void,
        router_kind: u32,
        router_rows: usize,
        gate_inp: *const c_void,
        gate_inp_kind: u32,
        gate: *const c_void,
        gate_kind: u32,
        up: *const c_void,
        up_kind: u32,
        down: *const c_void,
        down_kind: u32,
        middle: usize,
        input: *const f32,
        logits: *mut f32,
        shared_gate: *mut f32,
        shared_out: *mut f32,
    ) -> c_int;
    fn nova_cuda_host_register(handle: *mut c_void, host: *mut c_void, bytes: usize) -> c_int;
    fn nova_cuda_resident(handle: *mut c_void, tokens: usize, mode: c_int) -> c_int;
    fn nova_cuda_exact_gemm(handle: *mut c_void, on: c_int) -> c_int;
    fn nova_cuda_streams_download(handle: *mut c_void, tokens: usize, streams: *mut f32) -> c_int;
    fn nova_cuda_residual_tile(
        handle: *mut c_void,
        tokens: usize,
        branch: *const f32,
        inject: *const f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_experts_tile(
        handle: *mut c_void,
        tokens: usize,
        input: *const f32,
        groups: *const ExpertTileGroup,
        count: usize,
        lanes: *const u32,
        uses: usize,
        matrix_bytes: usize,
        output: *mut f32,
        pick_weights: *const f32,
        slot_use: *const u32,
        picks: usize,
        staged: *const u32,
    ) -> c_int;
    fn nova_cuda_expert_stage(
        handle: *mut c_void,
        groups: *const ExpertTileGroup,
        count: usize,
        capacity: usize,
    ) -> c_int;
    fn nova_cuda_stage_wait(handle: *mut c_void, release: c_int) -> c_int;
    fn nova_cuda_mem_info(handle: *mut c_void, free: *mut usize, total: *mut usize) -> c_int;
    fn nova_cuda_release_prefill(handle: *mut c_void) -> c_int;
    fn nova_cuda_set_reserve(handle: *mut c_void, reserve: usize) -> c_int;
    fn nova_cuda_project_tile(
        handle: *mut c_void,
        tokens: usize,
        items: *const NativeMany,
        count: usize,
        columns: usize,
        input: *const f32,
        output: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_attention_tile(
        handle: *mut c_void,
        tokens: usize,
        rows: usize,
        keys: *const f32,
        values: *const f32,
        query_gate: *const f32,
        selection: *const u32,
        counts: *const u32,
        out_weights: *const u8,
        output: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_delta_tile(
        handle: *mut c_void,
        tokens: usize,
        a_gamma: *const f32,
        a_down: *const u16,
        a_up: *const u16,
        state: *mut f32,
        cursor: u32,
        qkv_gate: *const u8,
        beta_alpha: *const u16,
        conv_kernel: *const f32,
        ssm_a: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        ssm_out: *const u8,
        f_gamma: *const f32,
        f_down: *const u16,
        f_up: *const u16,
        eps: f32,
        streams: *mut f32,
        hidden: *mut f32,
        inject: *mut f32,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_mixer_many(
        handle: *mut c_void,
        gamma: *const f32,
        down: *const u16,
        down_rows: usize,
        up: *const u16,
        eps: f32,
        items: *const NativeMany,
        count: usize,
        streams: *const f32,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_zero(handle: *mut c_void, device: *mut c_void, bytes: usize) -> c_int;
    fn nova_cuda_delta_state_bytes() -> usize;
    fn nova_cuda_state_copy(
        handle: *mut c_void,
        device: *mut c_void,
        host: *mut c_void,
        bytes: usize,
        to_device: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn nova_cuda_delta(
        handle: *mut c_void,
        state: *mut f32,
        cursor: u32,
        qkv_gate: *const u8,
        beta_alpha: *const u16,
        conv_kernel: *const f32,
        ssm_a: *const f32,
        dt_bias: *const f32,
        norm: *const f32,
        ssm_out: *const u8,
        eps: f32,
        input: *const f32,
        output: *mut f32,
    ) -> c_int;
    fn nova_cuda_error_string(status: c_int) -> *const c_char;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gguf::{
            fixture::{Fixture, TENSOR},
            BF16, F32,
        },
        q8,
    };

    fn workspace(columns: usize, rows: usize) -> Context {
        let options = CudaOptions {
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        Context::new(options, columns, rows).unwrap().0
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (row, (&value, &reference)) in actual.iter().zip(expected).enumerate() {
            let tolerance = 1e-5 * reference.abs().max(1.0);
            assert!(
                (value - reference).abs() <= tolerance,
                "row {row}: CUDA {value}, CPU {reference}, tolerance {tolerance}"
            );
        }
    }

    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn native_q8_gemv_matches_cpu_for_signed_values_and_fp16_scales() {
        const COLUMNS: usize = 2 * q8::BLOCK_ELEMS;
        const ROWS: usize = 7;
        let mut bytes = vec![0; ROWS * 2 * q8::BLOCK_BYTES];
        let scales: [u16; 4] = [0x3800, 0xbc00, 0x3c00, 0x0400];
        for (index, block) in bytes.chunks_exact_mut(q8::BLOCK_BYTES).enumerate() {
            let scale = match index {
                0 => 0,
                1 => 1,
                _ => scales[index % scales.len()],
            };
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (lane, q) in block[2..].iter_mut().enumerate() {
                *q = if index == 1 {
                    128
                } else {
                    (index * 19 + lane * 37) as u8
                };
            }
        }
        let x: [f32; COLUMNS] = std::array::from_fn(|i| (i as f32 - 24.0) * 3.0);
        let mut cpu = [0.0; ROWS];
        q8::dot_rows(&bytes, &x, &mut cpu).unwrap();
        let subnormal_sum = -128.0 * x[q8::BLOCK_ELEMS..].iter().sum::<f32>() * 2.0_f32.powi(-24);
        assert_eq!(cpu[0], subnormal_sum);

        let mut context = workspace(COLUMNS, ROWS);
        let device = context.allocate(bytes.len()).unwrap().unwrap();
        // A transfer boundary inside a Q8 block must keep the original byte layout.
        context.upload(&device, 0, &bytes[..35]).unwrap();
        context.upload(&device, 35, &bytes[35..]).unwrap();
        let mut gpu = [f32::NAN; ROWS];
        context
            .matvec(&device, q8::GGML_TYPE, &x, &mut gpu)
            .unwrap();
        assert_close(&gpu, &cpu);
    }

    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn native_bf16_and_f32_match_cpu_and_reject_out_of_bounds_requests() {
        const COLUMNS: usize = 45;
        const ROWS: usize = 7;
        let mut context = workspace(COLUMNS, ROWS);
        let x: [f32; COLUMNS] = std::array::from_fn(|i| (i as f32 - 19.0) / 8.0);
        let weights: Vec<f32> = (0..ROWS * COLUMNS)
            .map(|i| ((i * 13 % 47) as f32 - 23.0) / 8.0)
            .collect();
        let reference: Vec<f32> = weights
            .chunks_exact(COLUMNS)
            .map(|row| row.iter().zip(x).map(|(&w, value)| w * value).sum())
            .collect();
        for kind in [BF16, F32] {
            let mut bytes = Vec::new();
            for &value in &weights {
                if kind == BF16 {
                    bytes.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
                } else {
                    bytes.extend(value.to_le_bytes());
                }
            }
            let device = context.allocate(bytes.len()).unwrap().unwrap();
            assert!(context
                .upload(&device, bytes.len() - 1, &bytes[..2])
                .is_err());
            context.upload(&device, 0, &bytes).unwrap();
            let mut result = [999.0; ROWS];
            assert!(context
                .matvec(&device, kind, &x[..COLUMNS - 1], &mut result)
                .is_err());
            assert_eq!(result, [999.0; ROWS]);
            context.matvec(&device, kind, &x, &mut result).unwrap();
            assert_close(&result, &reference);
        }
    }

    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn routed_promotion_expires_and_respects_the_per_token_upload_limit() {
        let file = Fixture::new();
        let model = file.open();
        let tensor = &model.tensors[TENSOR];
        let range = model.tensor_range(tensor, 0, q8::BLOCK_BYTES).unwrap();
        let mut bytes = [0; q8::BLOCK_BYTES];
        model.read_range(range, &mut bytes).unwrap();
        let options = CudaOptions {
            weight_budget_bytes: 4 * range.len(),
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let mut backend = Backend::new(options, 0, q8::BLOCK_ELEMS, 1).unwrap();

        backend.begin_token();
        backend.promote_after_cpu(range, &bytes).unwrap();
        for _ in 0..=ROUTED_REUSE_WINDOW {
            backend.begin_token();
        }
        backend.promote_after_cpu(range, &bytes).unwrap();
        assert_eq!(backend.stats().routed_promotions, 0);

        backend.begin_token();
        backend.routed_upload_left = bytes.len() - 1;
        backend.promote_after_cpu(range, &bytes).unwrap();
        assert_eq!(backend.stats().resident_weight_bytes, 0);

        backend.begin_token();
        backend.promote_after_cpu(range, &bytes).unwrap();
        assert_eq!(backend.stats().routed_promotions, 1);
        assert_eq!(
            backend.routed_upload_left,
            ROUTED_UPLOAD_BYTES_PER_TOKEN - bytes.len()
        );
    }

    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn expert_batch_keeps_swiglu_on_device_and_preserves_output_order() {
        const WIDTH: usize = q8::BLOCK_ELEMS;
        const EXPERTS: usize = 2;
        let mut context = workspace((EXPERTS + 1) * WIDTH, EXPERTS * WIDTH);
        let input = [1.0 / WIDTH as f32; WIDTH];
        let mut expected = Vec::new();
        let mut allocations = Vec::new();
        for quants in [[1_i8, 2, 1], [-1, 1, 2]] {
            let matrices = quants.map(|quant| {
                let mut row = [quant as u8; q8::BLOCK_BYTES];
                row[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                row.repeat(WIDTH)
            });
            let [gate, up, down] = &matrices;
            let (mut g, mut u, mut activation, mut y) = ([0.0; WIDTH], [0.0; WIDTH], [0.0; WIDTH], [0.0; WIDTH]);
            q8::dot_rows(gate, &input, &mut g).unwrap();
            q8::dot_rows(up, &input, &mut u).unwrap();
            crate::ops::swiglu(&g, &u, &mut activation).unwrap();
            q8::dot_rows(down, &activation, &mut y).unwrap();
            expected.extend(y);
            allocations.push(matrices.map(|bytes| {
                let allocation = context.allocate(bytes.len()).unwrap().unwrap();
                context.upload(&allocation, 0, &bytes).unwrap();
                allocation
            }));
        }
        let batch: Vec<_> = allocations.iter().map(|[gate, up, down]| NativeExpert::new(gate, up, down)).collect();
        let mut output = [f32::NAN; EXPERTS * WIDTH];
        // SAFETY: all six device allocations outlive the call.
        unsafe { context.experts(&batch, WIDTH, &input, &mut output).unwrap() };
        assert_close(&output, &expected);
    }

    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn slab_slots_pack_expert_matrices_and_return_chunks_when_free() {
        let file = Fixture::new();
        let model = file.open();
        let bytes = 1_114_112; // one expert matrix
        let options = CudaOptions {
            weight_budget_bytes: 64 * bytes,
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let _ = &model;
        let mut backend = Backend::new(options, 4096, 4096, 1).unwrap();
        backend.begin_token();
        let free_before = backend.mem_free().unwrap();
        let mut held: Vec<Allocation> = (0..8)
            .map(|_| backend.allocate(WeightClass::Routed, bytes).unwrap().unwrap())
            .collect();
        let (stride, _) = slab_shape(bytes).unwrap();
        // Consecutive slots of one chunk, no overlap.
        for pair in held.windows(2) {
            let gap = pair[1].weights.as_ptr() as usize - pair[0].weights.as_ptr() as usize;
            assert_eq!(gap, stride);
        }
        let (chunks, reserved, used) = backend.slabs.lock().unwrap().usage();
        assert_eq!((chunks, used), (1, 8 * stride));
        assert!(reserved <= SLAB_CHUNK + SLAB_PAGE);
        // Writes land in the slot and do not disturb the neighbour.
        let pattern = vec![0x5a_u8; bytes];
        backend.context.upload(&held[3], 0, &pattern).unwrap();
        // Slots come back on drop and are reused.
        let address = held[5].weights;
        drop(held.remove(5));
        let again = backend.allocate(WeightClass::Routed, bytes).unwrap().unwrap();
        assert_eq!(again.weights, address);
        held.push(again);
        held.clear();
        assert_eq!(backend.slabs.lock().unwrap().usage().2, 0);
        backend.trim_slabs();
        assert_eq!(backend.slabs.lock().unwrap().usage(), (0, 0, 0));
        let free_after = backend.mem_free().unwrap();
        assert!(free_after + 4 * MIB >= free_before, "chunk VRAM returned to the driver");
    }

#[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn group_cache_evicts_whole_experts_and_never_leaves_partial_ones() {
        let file = Fixture::new();
        let model = file.open();
        let tensor = &model.tensors[TENSOR];
        let part = 17;
        let range = |n: u64| model.tensor_range(tensor, n * part as u64, part).unwrap();
        let a = [range(0), range(1), range(2)];
        let b = [range(3), range(4), range(5)];
        let options = CudaOptions {
            // routed share = budget / 4 = room for exactly one 3-matrix expert
            weight_budget_bytes: 12 * part,
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let mut backend = Backend::new(options, part, q8::BLOCK_ELEMS, 1).unwrap();
        backend.group_cache = true;
        let bytes = [0x11_u8; 17];
        let slices = [&bytes[..], &bytes[..], &bytes[..]];
        backend.begin_token();
        assert_eq!(backend.victim_upload_async(&a, slices).unwrap(), super::super::VictimUpload::Resident);
        backend.finish_uploads().unwrap();
        assert!(backend.has_expert(&a));
        // B does not fit and A is too young to evict: nothing changes.
        assert_eq!(backend.victim_upload_async(&b, slices).unwrap(), super::super::VictimUpload::Rejected);
        let stats = backend.stats();
        assert_eq!((stats.complete_experts, stats.incomplete_matrices, stats.partial_uploads), (1, 0, 0));
        for _ in 0..ROUTED_EVICT_MIN_AGE {
            backend.begin_token();
        }
        assert!(backend.victim_upload(&b, slices).unwrap());
        assert!(backend.has_expert(&b));
        assert!(a.iter().all(|r| !backend.weights.contains_key(r)), "A must leave VRAM whole");
        let stats = backend.stats();
        assert_eq!((stats.complete_experts, stats.incomplete_matrices, stats.evicted_experts), (1, 0, 1));
        assert_eq!(backend.resident[WeightClass::Routed as usize], 3 * part);
        assert_eq!(stats.spare_buffers, 0);
    }

#[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn recycling_uses_an_old_expert_buffer_and_keeps_pinned_weights() {
        let file = Fixture::new();
        let model = file.open();
        let tensor = &model.tensors[TENSOR];
        let row = q8::BLOCK_BYTES;
        let pinned = model.tensor_range(tensor, 0, row).unwrap();
        let old = model.tensor_range(tensor, row as u64, row).unwrap();
        let options = CudaOptions {
            weight_budget_bytes: 4 * row,
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let mut backend = Backend::new(options, row, q8::BLOCK_ELEMS, 1).unwrap();
        backend.begin_token();
        let fixed_buffer = backend.allocate(WeightClass::Output, row).unwrap().unwrap();
        backend.insert(WeightClass::Output, pinned, fixed_buffer);
        let expert_buffer = backend.allocate(WeightClass::Routed, row).unwrap().unwrap();
        let address = expert_buffer.weights;
        backend.insert(WeightClass::Routed, old, expert_buffer);

        assert!(backend.recycle_routed(row).is_none());
        for _ in 0..ROUTED_EVICT_MIN_AGE {
            backend.begin_token();
        }
        let reused = backend.recycle_routed(row).unwrap();
        assert_eq!(address, reused.weights);
        assert!(backend.weights.contains_key(&pinned));
        assert!(!backend.weights.contains_key(&old));
        assert_eq!(backend.stats().resident_weight_bytes, row);
    }

    /// r10.5: a fixed weight refused during a prompt is retried after the
    /// rescue (still refused here: nothing can be freed), then fits once the
    /// reserve is lowered to its floor; a failed prompt re-opens allocations.
    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn vram_fallback_rescue_floor_and_abort_reopen_allocations() {
        let file = Fixture::new();
        let model = file.open();
        let tensor = &model.tensors[TENSOR];
        let range = model.tensor_range(tensor, 0, 3 * q8::BLOCK_BYTES).unwrap();
        let request = Projection { tensor, start: 0, range, class: WeightClass::Dense };
        let options = CudaOptions {
            weight_budget_bytes: 64 * MIB,
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let mut backend = Backend::new(options, 0, q8::BLOCK_ELEMS, 1).unwrap();
        backend.fallback = true;
        backend.begin_prefill(16, 16);
        // Simulate another program holding all VRAM: the normal reserve is
        // everything that is free now.
        let free = backend.mem_free().unwrap();
        backend.reserve_bytes = free;
        backend.floor_bytes = 32 * MIB;
        assert_eq!(unsafe { nova_cuda_set_reserve(backend.context.handle.as_ptr(), free) }, 0);
        let mut scratch = Vec::new();
        assert!(!backend.ensure(&model, &request, true, &mut scratch).unwrap());
        let stats = backend.stats();
        assert_eq!((stats.prefill_rescues, stats.prefill_rescued), (1, 0));
        assert!(!backend.accepting_weights, "a refusal still pauses allocations");
        // Floor rung: the same weight fits with the reserve at its floor.
        assert!(backend.set_floor(true));
        assert!(backend.ensure(&model, &request, true, &mut scratch).unwrap());
        let stats = backend.stats();
        assert_eq!((stats.prefill_rescues, stats.prefill_rescued, stats.prefill_floor_allocations), (2, 1, 1));
        assert!(backend.set_floor(false));
        // A failed prompt closes and re-opens allocations.
        backend.accepting_weights = false;
        backend.abort_prefill();
        assert!(!backend.prefill_open);
        assert!(backend.accepting_weights);
        assert!(!backend.floor_on);
        // The rescue budget is per prompt and only while a prompt is open.
        backend.reserve_bytes = 32 * MIB;
        assert_eq!(unsafe { nova_cuda_set_reserve(backend.context.handle.as_ptr(), 32 * MIB) }, 0);
        backend.accepting_weights = false;
        backend.begin_prefill(16, 16);
        assert!(backend.accepting_weights, "room again before a prompt");
        assert_eq!(backend.rescues_left, RESCUES_PER_PROMPT);
    }

    /// r10.5: a prompt tile's rows do not depend on how many tokens share the
    /// tile (same kernel class), so a halved retry computes the same rows.
    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn prompt_tile_rows_do_not_depend_on_tile_size() {
        let file = Fixture::new();
        let model = file.open();
        let tensor = &model.tensors[TENSOR];
        let range = model.tensor_range(tensor, 0, 3 * q8::BLOCK_BYTES).unwrap();
        let request = [Projection { tensor, start: 0, range, class: WeightClass::Dense }];
        let options = CudaOptions {
            weight_budget_bytes: 64 * MIB,
            reserve_bytes: 32 * MIB,
            ..CudaOptions::default()
        };
        let mut backend = Backend::new(options, 0, q8::BLOCK_ELEMS, 1).unwrap();
        let columns = q8::BLOCK_ELEMS;
        let tokens = 256;
        let input: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 7919) % 1013) as f32 / 97.0 - 5.0)
            .collect();
        let mut scratch = Vec::new();
        let mut whole = vec![f32::NAN; tokens * 3];
        assert!(backend.project_tile(&model, &request, tokens, &input, &mut whole, &mut scratch).unwrap());
        for tile in [128, 64, 32, 8] {
            let mut parts = vec![f32::NAN; tokens * 3];
            for (index, chunk) in input.chunks(tile * columns).enumerate() {
                let n = chunk.len() / columns;
                let out = &mut parts[index * tile * 3..index * tile * 3 + n * 3];
                assert!(backend.project_tile(&model, &request, n, chunk, out, &mut scratch).unwrap());
            }
            assert!(
                whole.iter().zip(&parts).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{tile}-token tiles differ from one {tokens}-token tile"
            );
        }
    }
}
