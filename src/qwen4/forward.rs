//! Single-sequence text forward for the validated qwen4exp GGUF profile.

mod attention;
#[cfg(feature = "cuda")]
mod cuda;
mod delta;
mod dflash;
mod experts;
mod ple;
mod prefill;
mod reader;
mod snapshot;

pub use dflash::{DFlashCounters, TAP_BLOCKS as DFLASH_TAP_BLOCKS, BLOCK as DFLASH_BLOCK};
pub use experts::ExpertStoreStats;

/// Outcome of `Backend::victim_upload_async`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum VictimUpload {
    /// Not uploaded; the expert stays in RAM.
    Rejected,
    /// All three matrices are resident now.
    Resident,
    /// All three matrices are resident after `finish_uploads`.
    Queued,
    /// Some matrices are queued, the expert stays in RAM.
    Partial,
}

#[cfg(feature = "cuda")]
pub use cuda::{CudaOptions, CudaStats};

use super::exp;
use crate::{
    gguf::{FileRange, ModelFile, Tensor},
    ops::{rms_norm, route_topk, sigmoid, swiglu},
    pool::Pool,
    profile::{self, Phase},
};
use experts::{CpuExperts, ExpertStore, Matrices, MATRIX_BYTES};
use reader::Reader;
use std::{io, time::Instant};

const WIDTH: usize = exp::EMBEDDING_WIDTH as usize;
const STREAMS: usize = exp::HC_STREAMS;
const WIDE: usize = WIDTH * STREAMS;
const RANK: usize = exp::HC_RANK;
const EPS: f32 = exp::EPSILON;
const TAPS: usize = exp::CONV_TAPS;
/// Round 9: most tokens in one small-batch verify pass.
pub const MAX_BATCH_LANES: usize = 8;
/// Round 9: page-locked share of physical RAM (Basalt's WDDM roof).
const PINNED_ROOF_PERCENT: usize = 45;

/// A stateful text forward pass. Use one instance per sequence.
///
/// The caller supplies token IDs and owns the logits buffer. Model reads are
/// bounded, and the optional weight cache is separate from recurrent/KV state.
pub struct Forward<'a> {
    reader: Reader<'a>,
    pool: Pool,
    layers: Vec<LayerState>,
    ple: ple::State,
    /// Background PLE row reads (None until first decode step; inner None = off).
    ple_prefetch: Option<Option<ple::RowPrefetch>>,
    scratch: Scratch,
    previous: [u32; exp::PLE_NGRAM - 1],
    position: usize,
    /// Tokens evaluated with logits (decode steps), for periodic hot-expert saves.
    decoded: u64,
    context_limit: usize,
    needs_reset: bool,
    /// Address of the page-locked expert slab, unlocked on drop.
    pinned_slab: Vec<usize>,
    prefill: Option<Box<prefill::Scratch>>,
    grouped_prefill: Option<Box<prefill::ExpertTile>>,
    /// Multimodal RoPE position (t, h, w) of every cache index. Text tokens
    /// use the same value on all three axes; picture tokens use their grid.
    ropes: Vec<[u32; 3]>,
    /// RoPE position of the next text token.
    rope_next: u32,
    /// Picture embeddings being fed (see `advance_media`).
    media: Option<MediaRun>,
    /// Round 9: set while a small-batch verify pass runs (PLE then reads its
    /// rows directly instead of through the single-token prefetcher).
    batch_mode: bool,
    /// Round 9: how to roll back the last verify pass (`rollback_batch`).
    batch_undo: Option<Box<BatchUndo>>,
    verify_journal: bool,
    /// Round 10 DFlash 2 tap rows of a grouped prompt tile.
    prompt_taps: Vec<f32>,
    prompt_tap_rows: Vec<f32>,
    prompt_tap_mask: u32,
    /// Round 10 incremental prefill: a batch pass without the output head.
    skip_head: bool,
    /// Round 9: verify-pass scratch, reused between passes.
    lanes: LaneScratch,
    /// Draft-model interface (DFlash 2): blocks whose attention-side mixer
    /// output (the WIDTH vector the hyper-connection mixer feeds to the
    /// block, i.e. the hidden state after the previous layer) is kept for
    /// every committed token, concatenated in `taps` order.
    taps: Vec<u32>,
    tap_values: Vec<f32>,
    /// Round 10: tap rows of the last verify pass, lane-major.
    batch_taps: Vec<f32>,
    /// Round 10: tap rows of committed tokens not yet taken by the drafter
    /// (`taps.len() * WIDTH` floats per token), the first at `tap_first`.
    tap_log: Vec<f32>,
    tap_first: usize,
    /// Round 10 DFlash 2 drafter (GPU), when loaded.
    dflash: Option<Box<dflash::DFlash>>,
    /// r10.5 VRAM fallback for grouped prompt tiles.
    tile_ladder: prefill::TileLadder,
}

/// r10.5: where a prompt tile can be rewound to after running out of VRAM.
enum TileMark {
    /// The sequence was empty: rewinding is a reset.
    Fresh,
    Checkpoint(Checkpoint),
    /// No rewind possible (picture in flight, or the checkpoint failed).
    None,
}

/// Round 9: everything needed to drop the unaccepted tail of a verify pass.
struct BatchUndo {
    start: usize,
    lanes: usize,
    /// PLE n-gram history and next text RoPE position after each lane.
    previous: Vec<[u32; exp::PLE_NGRAM - 1]>,
    rope_next: Vec<u32>,
    /// Per attention block: cache marks after each lane.
    attention: Vec<(usize, Vec<attention::Mark>)>,
    /// Per GPU DeltaNet block: convolution cursor after each lane (state
    /// snapshots after lanes 0..lanes-1 live in VRAM, slot = lane).
    delta: Vec<(usize, Vec<usize>)>,
    /// PLE convolution row overwritten by each lane.
    ple: Vec<(usize, Vec<f32>)>,
}

/// Latency round: an in-memory sequence checkpoint (`Forward::checkpoint`).
pub struct Checkpoint {
    position: usize,
    previous: [u32; exp::PLE_NGRAM - 1],
    rope_next: u32,
    attention: Vec<(usize, attention::Mark)>,
    delta: Vec<(usize, Vec<u8>)>,
    ple: Vec<u8>,
    bytes: usize,
}

impl Checkpoint {
    /// Number of sequence tokens before the checkpoint.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Host bytes held by the checkpoint.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Round 11: write the checkpoint into a multi-point snapshot. Together
    /// with the full state of the same sequence (written before it), a later
    /// load can return exactly to this point: the KV caches are truncated to
    /// the recorded lengths and the DeltaNet / convolution / PLE states,
    /// which cannot be truncated, are replaced by the copies taken here.
    pub fn write_to(&self, out: &mut dyn io::Write) -> io::Result<()> {
        use snapshot::{put_bytes, put_u64};
        out.write_all(CHECKPOINT_TAG)?;
        put_u64(out, self.position as u64)?;
        put_u64(out, self.previous.len() as u64)?;
        for &token in &self.previous {
            put_u64(out, token as u64)?;
        }
        put_u64(out, self.rope_next as u64)?;
        put_u64(out, self.attention.len() as u64)?;
        for (block, mark) in &self.attention {
            put_u64(out, *block as u64)?;
            mark.write(out)?;
        }
        put_u64(out, self.delta.len() as u64)?;
        for (block, bytes) in &self.delta {
            put_u64(out, *block as u64)?;
            put_bytes(out, bytes)?;
        }
        put_bytes(out, &self.ple)
    }

    /// Round 11: read a checkpoint written by `write_to`. The result is only
    /// valid for the sequence of the same snapshot file; `restore_checkpoint`
    /// still checks that it lies inside the current sequence.
    pub fn read_from(input: &mut dyn io::Read) -> io::Result<Self> {
        use snapshot::{bad, get_bytes, get_u64};
        let mut tag = [0u8; 8];
        input.read_exact(&mut tag)?;
        if &tag != CHECKPOINT_TAG {
            return Err(bad("not a checkpoint record"));
        }
        let position = get_u64(input)? as usize;
        let mut previous = [0u32; exp::PLE_NGRAM - 1];
        if get_u64(input)? as usize != previous.len() {
            return Err(bad("checkpoint n-gram width"));
        }
        for slot in previous.iter_mut() {
            *slot = get_u64(input)? as u32;
        }
        let rope_next = get_u64(input)? as u32;
        let count = get_u64(input)? as usize;
        if count > 4096 {
            return Err(bad("checkpoint attention count"));
        }
        let mut attention = Vec::with_capacity(count);
        for _ in 0..count {
            let block = get_u64(input)? as usize;
            attention.push((block, attention::Mark::read(input)?));
        }
        let count = get_u64(input)? as usize;
        if count > 4096 {
            return Err(bad("checkpoint delta count"));
        }
        let mut delta = Vec::with_capacity(count);
        for _ in 0..count {
            let block = get_u64(input)? as usize;
            delta.push((block, get_bytes(input)?));
        }
        let ple = get_bytes(input)?;
        let bytes = delta.iter().map(|(_, b)| b.len()).sum::<usize>() + ple.len();
        Ok(Self { position, previous, rope_next, attention, delta, ple, bytes })
    }
}

/// Round 11: record tag of a checkpoint inside a multi-point snapshot.
const CHECKPOINT_TAG: &[u8; 8] = b"NOVACKP1";

/// Round 9: per-lane buffers of the verify pass.
#[derive(Default)]
struct LaneScratch {
    streams: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    branch: Vec<f32>,
    injects: Vec<[f32; STREAMS]>,
    routes: Vec<LaneRoute>,
    packed: Vec<f32>,
    tile_inject: Vec<f32>,
    /// Round 10: attention-side mixer outputs, attention branch and tile buffers.
    attn_hidden: Vec<f32>,
    attention: attention::TileScratch,
    marks: Vec<attention::Mark>,
    router: Vec<f32>,
    ple_rows: Vec<f32>,
}

/// Round 9: one lane's router outputs for `MoeScratch::apply_lanes`.
struct LaneRoute {
    logits: Vec<f32>,
    shared: f32,
    next: Option<Vec<f32>>,
}

/// Round 9: counters of the small-batch verify path (telemetry).
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchCounters {
    pub passes: u64,
    pub lanes: u64,
    pub rollbacks: u64,
    pub rolled_back_tokens: u64,
    pub refused: u64,
    pub cpu_union_experts: u64,
    pub cpu_lane_experts: u64,
    pub snapshot_bytes: u64,
    /// Round 10.3: GPU hot placement uploads / evictions (all tokens).
    pub hot_uploads: u64,
    pub hot_evictions: u64,
    /// Round 10.3: routed-expert picks of rejected draft lanes that were
    /// kept out of the usage statistics (hot placement and the saved hot list).
    pub dropped_lane_uses: u64,
}

/// r10.5: counters of the prompt VRAM fallback (telemetry, engine lifetime).
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillFallback {
    /// Tile attempts retried after running out of VRAM (any rung).
    pub retries: u64,
    /// Tiles halved.
    pub halvings: u64,
    /// Tiles run with the reserve lowered to its floor.
    pub floor_tiles: u64,
    /// Prompts finished on the CPU prompt path.
    pub cpu_fallbacks: u64,
    /// Prompts that failed even so.
    pub failures: u64,
    /// Preflight refusals (a weight did not fit before the tile started).
    pub preflight_misses: u64,
    /// Smallest tile a retry used (0: none yet) and the current tile cap.
    pub smallest_tile: usize,
    pub tile_cap: usize,
}

/// Picture tokens fed in place of word embeddings at cache indices
/// `start..start + positions.len()`.
struct MediaRun {
    start: usize,
    embeds: Vec<f32>,
    positions: Vec<[u32; 3]>,
}

enum LayerState {
    Delta(delta::State),
    Attention(attention::State),
}

impl Drop for Forward<'_> {
    fn drop(&mut self) {
        // Unlock the slab while both the CUDA context and the slab still exist.
        for base in std::mem::take(&mut self.pinned_slab) {
            self.reader.pin_host(base as *mut u8, 0);
        }
    }
}

impl<'a> Forward<'a> {
    /// Validate the profile and start an empty sequence.
    ///
    /// `context_limit` bounds the number of tokens in the sequence. KV memory
    /// grows with the tokens consumed. Use zero `weight_cache_bytes` for direct
    /// file reads or set a limit for resident weight slices.
    pub fn new(
        model: &'a ModelFile,
        context_limit: usize,
        weight_cache_bytes: usize,
    ) -> io::Result<Self> {
        if model.architecture != exp::ARCHITECTURE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "forward requires qwen4exp",
            ));
        }
        if context_limit == 0 || context_limit > exp::CONTEXT_LENGTH as usize {
            return Err(bad_input("context limit is outside the checkpoint context"));
        }
        exp::validate(model)?;

        let layers = (0..exp::BLOCK_COUNT)
            .map(|block| {
                if exp::full_attention(block) {
                    LayerState::Attention(attention::State::new())
                } else {
                    LayerState::Delta(delta::State::new())
                }
            })
            .collect();
        let pool = Pool::new(Pool::default_threads());
        let store = ExpertStore::new(model, &pool, ExpertStore::default_budget())?;
        Ok(Self {
            reader: Reader::new(model, weight_cache_bytes)?,
            pool,
            layers,
            ple: ple::State::new(),
            ple_prefetch: None,
            scratch: Scratch::new(store),
            previous: [exp::PLE_EOS; exp::PLE_NGRAM - 1],
            position: 0,
            decoded: 0,
            context_limit,
            needs_reset: false,
            pinned_slab: Vec::new(),
            prefill: (exp::PLE_LAYER != 0
                && std::env::var("NOVA_BATCHED_PREFILL").is_ok_and(|value| value == "1"))
                .then(|| Box::new(prefill::Scratch::new())),
            grouped_prefill: std::env::var("NOVA_GROUPED_PREFILL")
                .is_ok_and(|value| value == "1")
                .then(|| Box::new(prefill::ExpertTile::new())),
            ropes: Vec::new(),
            rope_next: 0,
            media: None,
            batch_mode: false,
            batch_undo: None,
            verify_journal: false,
            skip_head: false,
            prompt_taps: Vec::new(),
            prompt_tap_rows: Vec::new(),
            prompt_tap_mask: 0,
            lanes: LaneScratch::default(),
            taps: Vec::new(),
            tap_values: Vec::new(),
            batch_taps: Vec::new(),
            tap_log: Vec::new(),
            tap_first: 0,
            dflash: None,
            tile_ladder: prefill::TileLadder::from_env(prefill::GROUPED_BATCH),
        })
    }

    /// Opt in to CUDA for eligible matrix-vector projections.
    /// The CPU also handles projections that miss VRAM or exceed its budget.
    #[cfg(feature = "cuda")]
    pub fn with_cuda(
        model: &'a ModelFile,
        context_limit: usize,
        weight_cache_bytes: usize,
        options: CudaOptions,
    ) -> io::Result<Self> {
        let mut forward = Self::new(model, context_limit, weight_cache_bytes)?;
        forward.reader.enable_cuda(options, WIDE, exp::VOCAB_SIZE as usize)?;
        // Round 9: speculative verify keeps a DeltaNet state snapshot per
        // block and drafted token; take that VRAM before experts fill it.
        let mode = std::env::var("NOVA_SPEC_MODE").map(|v| v.to_ascii_lowercase()).unwrap_or_default();
        let wanted = (std::env::var("NOVA_SPECULATIVE").is_ok_and(|v| v == "1")
            || matches!(mode.as_str(), "lookup" | "dflash" | "auto"))
            && mode != "off"
            && std::env::var("NOVA_SPECULATIVE").map_or(true, |v| v != "0");
        // Round 10 incremental prefill also runs through the verify path.
        // `auto` (latency round): the threshold adapts in nova_serve.
        let incremental = std::env::var("NOVA_INCREMENTAL_PREFILL").is_ok_and(|v| {
            v.eq_ignore_ascii_case("auto") || v.parse::<usize>().is_ok_and(|n| n > 0)
        });
        if (wanted || incremental) && std::env::var("NOVA_SMALL_BATCH").map_or(true, |v| v != "0") {
            let k = std::env::var("NOVA_SPEC_LENGTH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, MAX_BATCH_LANES - 1);
            let delta = forward.layers.iter().filter(|l| matches!(l, LayerState::Delta(_))).count();
            // Round 10 tiles with journaled rollback (default); NOVA_BATCH_VERIFY=0
            // keeps the Round 9 per-lane path and snapshots.
            let journal = std::env::var("NOVA_BATCH_VERIFY")
                .or_else(|_| std::env::var("NOVA_R10_BATCH"))
                .map_or(true, |v| v != "0");
            if journal {
                let mut ready = true;
                for block in 0..exp::BLOCK_COUNT {
                    if matches!(forward.layers[block as usize], LayerState::Delta(_))
                        && !forward.reader.reserve_journal(block)? {
                        ready = false;
                        break;
                    }
                }
                forward.verify_journal = ready;
                if !ready { forward.reader.drop_snapshots(); }
            }
            let want = delta * if forward.verify_journal { 1 } else { k };
            let got = forward.reader.reserve_snapshots(want)?;
            eprintln!(
                "speculative verify: reserved {got}/{want} DeltaNet snapshots ({} MiB VRAM)",
                forward.reader.snapshot_bytes() >> 20
            );
        }
        // Page-lock the RAM expert slab so prompt tiles upload experts by
        // direct DMA (about twice the pageable copy rate).
        // NOVA_PIN_SLAB_MIB caps how much is locked (default: as much as the driver allows).
        if std::env::var("NOVA_PIN_SLAB").map_or(true, |value| value != "0") {
            // Round 9 (NOVA_ADAPTIVE_CACHE): on WDDM, page-locking more than
            // ~45% of physical RAM starves the driver's own allocations
            // (Basalt's measured roof); cap the pinned slab there unless
            // NOVA_PIN_SLAB_MIB says otherwise.
            let roof = (r9_flag("NOVA_ADAPTIVE_CACHE"))
                .then(experts::total_memory)
                .flatten()
                .map_or(usize::MAX, |total| total / 100 * PINNED_ROOF_PERCENT);
            let limit = std::env::var("NOVA_PIN_SLAB_MIB")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .map_or(roof, |mib| mib << 20);
            let started = Instant::now();
            let mut pinned = 0usize;
            for (base, bytes) in forward.scratch.moe.store.slab_pieces(1 << 30) {
                if pinned + bytes > limit || !forward.reader.pin_host(base, bytes) {
                    break;
                }
                forward.pinned_slab.push(base as usize);
                pinned += bytes;
            }
            // Leave ~2 GiB of the driver's page-lock allowance for the tile
            // staging buffers (cudaMallocHost), which otherwise fail.
            let mut headroom = 0usize;
            while headroom < 2 << 30 {
                let Some(base) = forward.pinned_slab.pop() else {
                    break;
                };
                forward.reader.pin_host(base as *mut u8, 0);
                let piece = pinned.min(1 << 30).max(1);
                headroom += piece;
                pinned -= piece.min(pinned);
            }
            let pieces = forward.pinned_slab.len();
            forward.scratch.moe.store.set_pinned_pieces(pieces, 1 << 30);
            eprintln!(
                "pinned expert slab: {} MiB in {} pieces, {:.2} s",
                pinned >> 20,
                forward.pinned_slab.len(),
                started.elapsed().as_secs_f64()
            );
        }
        forward.preload_hot_experts();
        Ok(forward)
    }

    /// NOVA_HOT_EXPERTS=<file>: read the experts most used in earlier runs into
    /// RAM in the background, so the first chat after a start is not cold.
    pub fn preload_hot_experts(&mut self) {
        if let Some(path) = hot_experts_path() {
            // Keep ~10% of the slots free for the first prompt's own experts.
            let spare = self.scratch.moe.store.capacity() / 10;
            let queued = self.scratch.moe.store.preload_hot(&path, spare);
            if queued > 0 {
                eprintln!("hot experts: reading {queued} into RAM from {}", path.display());
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_stats(&self) -> Option<CudaStats> {
        self.reader.cuda_stats()
    }

    /// RAM expert tier counters.
    pub fn expert_stats(&self) -> ExpertStoreStats {
        self.scratch.moe.store.stats()
    }

    /// Counters sampled once per token by `telemetry::TokenMeter`.
    pub fn telemetry_counters(&self) -> crate::telemetry::EngineCounters {
        let e = self.scratch.moe.store.stats();
        #[cfg(feature = "cuda")]
        let gpu = self.reader.cuda_complete_experts();
        #[cfg(not(feature = "cuda"))]
        let gpu = 0;
        crate::telemetry::EngineCounters {
            expert_hits: e.hits,
            expert_misses: e.misses,
            expert_read_bytes: e.read_bytes,
            prefetched: e.prefetched,
            prefetch_used: e.prefetch_used,
            blocking_waits: e.blocking_waits,
            promoted_prefetches: e.promoted_prefetches,
            parked_slots: e.parked_slots as u64,
            resident_experts: e.resident_experts as u64,
            gpu_complete_experts: gpu as u64,
        }
    }

    /// Hit and miss counters for the general RAM weight cache, if enabled.
    pub fn weight_cache_counters(&self) -> Option<crate::weights::Counters> {
        self.reader.weight_cache_counters()
    }

    /// Currently buffered Q8_0 output weights in the dedicated RAM allocation.
    pub fn output_ram_bytes(&self) -> usize {
        self.reader.output_ram_bytes()
    }

    /// Used and reserved bytes for the host KV and QSA pool vectors.
    pub fn attention_cache_bytes(&self) -> (usize, usize) {
        let mut used = 0;
        let mut reserved = 0;
        for layer in &self.layers {
            if let LayerState::Attention(state) = layer {
                let (layer_used, layer_reserved) = state.cache_bytes();
                used += layer_used;
                reserved += layer_reserved;
            }
        }
        (used, reserved)
    }

    /// Threads used for CPU expert and recurrent work.
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    pub const fn vocab_size(&self) -> usize {
        exp::VOCAB_SIZE as usize
    }

    /// Tokens this sequence may hold.
    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    /// Number of successfully consumed tokens.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Consume a prompt token and update the sequence without projecting logits.
    pub fn advance(&mut self, token: u32) -> io::Result<()> {
        self.step(token, None, None)
    }

    /// Number of prompt tokens in one prefill tile.
    pub fn prompt_batch_size(&self) -> usize {
        if self.grouped_prefill.is_some() {
            prefill::GROUPED_BATCH
        } else if self.prefill.is_some() {
            prefill::BATCH
        } else {
            1
        }
    }

    /// Consume prompt tokens. Grouped prefill commits only complete tiles.
    /// If evaluation fails after updating state, call `reset` before retrying.
    ///
    /// r10.5: a grouped GPU tile that runs out of VRAM is rewound and
    /// retried down the `prefill::Rung` ladder instead of failing the prompt.
    pub fn advance_prompt(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.scratch.moe.flush_victims(&mut self.reader)?;
        if self.needs_reset {
            return Err(io::Error::other("call reset after a failed forward pass"));
        }
        if tokens.len() > self.context_limit - self.position {
            return Err(bad_input("prompt exceeds the remaining context"));
        }
        if tokens.iter().any(|&token| u64::from(token) >= exp::VOCAB_SIZE) {
            return Err(bad_input("token ID is outside the checkpoint vocabulary"));
        }
        let batch = self.prompt_batch_size();
        let ladder_on = self.tile_ladder.enabled
            && self.grouped_prefill.is_some()
            && self.reader.has_gpu()
            && std::env::var("NOVA_GPU_PREFILL").map_or(true, |value| value != "0");
        if ladder_on && tokens.len() > 1 {
            self.tile_ladder.begin_prompt();
        }
        let first = if ladder_on { self.tile_ladder.tile_len(batch, tokens.len()) } else { batch };
        if tokens.len() > 1 {
            self.reader
                .begin_prefill(tokens.len().min(first), self.position + tokens.len());
        }
        let mut grouped = self.grouped_prefill.take();
        let mut mixer = self.prefill.take();
        let result = if ladder_on {
            let tile = grouped.as_mut().expect("checked above");
            let result = self.ladder_prompt(tokens, batch, tile, mixer.as_deref_mut());
            tile.force_cpu = false;
            self.reader.prefill_floor(false);
            result
        } else {
            tokens.chunks(batch).try_for_each(|tile| {
                if tile.len() == 1 {
                    return self.advance(tile[0]);
                }
                if let Some(grouped) = &mut grouped {
                    grouped.advance(self, tile, mixer.as_deref_mut())?;
                } else {
                    let work = mixer.as_mut().expect("a multi-token tile requires a prefill path");
                    let started = Instant::now();
                    work.prepare(&mut self.reader, &self.pool, tile)?;
                    profile::add(Phase::PrefillMixer, started);
                    profile::add(Phase::Mixer, started);
                    for (lane, &token) in tile.iter().enumerate() {
                        self.step(token, None, Some(work.token(lane)))?;
                    }
                }
                Ok(())
            })
        };
        self.prefill = mixer;
        self.grouped_prefill = grouped;
        result
    }

    /// r10.5: grouped prompt tiles with the VRAM fallback ladder.
    fn ladder_prompt(
        &mut self,
        tokens: &[u32],
        batch: usize,
        grouped: &mut prefill::ExpertTile,
        mut mixer: Option<&mut prefill::Scratch>,
    ) -> io::Result<()> {
        // Below this many tokens a tile is not checkpointed unless VRAM is
        // tight (a checkpoint copies ~64 MiB of DeltaNet state).
        let checkpoint_min = std::env::var("NOVA_PREFILL_CHECKPOINT_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256);
        let mut at = 0;
        while at < tokens.len() {
            let rest = &tokens[at..];
            let mut attempt = prefill::Attempt::new(self.tile_ladder.tile_len(batch, rest.len()));
            if attempt.tokens == 1 {
                self.advance(rest[0])?;
                at += 1;
                continue;
            }
            // Weights first: a refusal here has changed nothing yet.
            if !grouped.force_cpu {
                loop {
                    if self.reader.preflight_prefill_gpu()? {
                        break;
                    }
                    self.tile_ladder.counters.preflight_misses += 1;
                    let cpu_ok = self.cpu_prompt_ok();
                    let rung = self.tile_ladder.next(&mut attempt, false, cpu_ok);
                    eprintln!(
                        "prefill fallback: weights of a {}-token tile at position {} do not fit in VRAM; next: {}",
                        attempt.tokens,
                        self.position,
                        rung_text(rung)
                    );
                    match rung {
                        prefill::Rung::Relieve => self.reader.prefill_relieve(256 << 20),
                        prefill::Rung::Floor => {
                            if !self.reader.prefill_floor(true) {
                                attempt.floor = true;
                            }
                        }
                        prefill::Rung::Cpu => {
                            grouped.force_cpu = true;
                            break;
                        }
                        prefill::Rung::Smaller(_) => {}
                        prefill::Rung::Fail => {
                            return Err(prefill::vram_unavailable(
                                "the GPU prompt weights do not fit in VRAM and the sequence cannot move to the CPU",
                            ));
                        }
                    }
                }
            }
            loop {
                let tight = self
                    .reader
                    .vram_above_reserve()
                    .is_some_and(|free| free < 1536 << 20);
                let mark = if grouped.force_cpu {
                    TileMark::None
                } else if self.position == 0 && self.media.is_none() {
                    TileMark::Fresh
                } else if self.media.is_none() && (attempt.tokens >= checkpoint_min || tight) {
                    self.checkpoint().map_or(TileMark::None, TileMark::Checkpoint)
                } else {
                    TileMark::None
                };
                let tile = &rest[..attempt.tokens];
                let error = match grouped.advance(self, tile, mixer.as_deref_mut()) {
                    Ok(()) => {
                        at += tile.len();
                        if attempt.floor {
                            self.reader.prefill_floor(false);
                        }
                        break;
                    }
                    Err(error) => error,
                };
                if error.kind() != io::ErrorKind::OutOfMemory || matches!(mark, TileMark::None) {
                    return Err(error);
                }
                // Rewind to the start of the tile; the stage buffer goes too.
                let _ = self.reader.stage_wait_gpu(true);
                match &mark {
                    TileMark::Fresh => {
                        self.reset();
                    }
                    TileMark::Checkpoint(checkpoint) => {
                        if let Err(rewind) = self.restore_checkpoint(checkpoint) {
                            eprintln!("prefill fallback: rewind failed ({rewind}); the sequence was reset");
                            return Err(error);
                        }
                    }
                    TileMark::None => unreachable!("checked above"),
                }
                let cpu_ok = self.cpu_prompt_ok();
                let rung = self.tile_ladder.next(&mut attempt, true, cpu_ok);
                eprintln!(
                    "prefill fallback: tile at position {} ran out of VRAM ({error}); next: {}",
                    self.position,
                    rung_text(rung)
                );
                match rung {
                    prefill::Rung::Relieve | prefill::Rung::Smaller(_) => {
                        self.reader.prefill_relieve(256 << 20);
                    }
                    prefill::Rung::Floor => {
                        self.reader.prefill_relieve(256 << 20);
                        if !self.reader.prefill_floor(true) {
                            attempt.floor = true;
                        }
                    }
                    prefill::Rung::Cpu => grouped.force_cpu = true,
                    prefill::Rung::Fail => return Err(error),
                }
                // The scratch is sized again by the next tile.
                self.reader
                    .begin_prefill(attempt.tokens, self.position + rest.len());
            }
        }
        Ok(())
    }

    /// r10.5: the CPU prompt path can carry on only while no DeltaNet state
    /// of this sequence lives on the GPU (it cannot move back to the CPU).
    fn cpu_prompt_ok(&self) -> bool {
        std::env::var("NOVA_PREFILL_CPU_FALLBACK").map_or(true, |v| v != "0")
            && self.media.is_none()
            && self.layers.iter().all(|layer| match layer {
                LayerState::Delta(state) => !state.on_gpu(),
                LayerState::Attention(_) => true,
            })
    }

    /// r10.5: counters of the prompt VRAM fallback.
    pub fn prefill_fallback(&self) -> PrefillFallback {
        self.tile_ladder.counters
    }

    /// Routed expert evaluations and distinct expert acquisitions in grouped prefill.
    pub fn grouped_prefill_counts(&self) -> (u64, u64) {
        self.grouped_prefill.as_ref().map_or((0, 0), |tile| tile.counts())
    }

    /// Consume a token and write the logits for the next token.
    ///
    /// Use the logits only on success. After a read or arithmetic failure the
    /// caller must reset the sequence before submitting another token.
    pub fn forward_token(&mut self, token: u32, logits: &mut [f32]) -> io::Result<()> {
        if logits.len() != self.vocab_size() {
            return Err(bad_input(
                "logits buffer must match the checkpoint vocabulary",
            ));
        }
        self.step(token, Some(logits), None)
    }

    /// Write the whole sequence state (KV cache, DeltaNet memories including
    /// the GPU-resident ones, convolution histories, PLE n-gram) so a later
    /// `load_state` continues exactly where this sequence is now.
    pub fn save_state(&mut self, out: &mut dyn io::Write) -> io::Result<()> {
        use snapshot::put_u64;
        self.scratch.moe.flush_victims(&mut self.reader)?;
        if self.needs_reset {
            return Err(snapshot::bad("the sequence failed; nothing to save"));
        }
        out.write_all(snapshot::MAGIC)?;
        put_u64(out, self.position as u64)?;
        put_u64(out, self.previous.len() as u64)?;
        for &token in &self.previous {
            put_u64(out, token as u64)?;
        }
        put_u64(out, self.layers.len() as u64)?;
        for (block, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerState::Attention(state) => {
                    put_u64(out, 0)?;
                    state.save(out)?;
                }
                LayerState::Delta(state) => {
                    put_u64(out, 1)?;
                    state.save(out, &mut self.reader, block as u32)?;
                }
            }
        }
        self.ple.save(out)?;
        // Version 2 trailer: the multimodal RoPE table (pictures shift positions).
        out.write_all(snapshot::ROPE_TAG)?;
        put_u64(out, self.rope_next as u64)?;
        put_u64(out, self.ropes.len() as u64)?;
        let flat: Vec<f32> = self.ropes.iter().flatten().map(|&v| f32::from_bits(v)).collect();
        snapshot::put_f32s(out, &flat)
    }

    /// Replace the current sequence with one written by `save_state`. On an
    /// error the sequence is reset (empty), never half loaded.
    pub fn load_state(&mut self, input: &mut dyn io::Read) -> io::Result<()> {
        self.reset();
        let result = self.read_state(input);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn read_state(&mut self, input: &mut dyn io::Read) -> io::Result<()> {
        use snapshot::{bad, get_u64};
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic)?;
        if &magic != snapshot::MAGIC {
            return Err(bad("not a Nova snapshot"));
        }
        let position = get_u64(input)? as usize;
        if position > self.context_limit {
            return Err(bad("longer than this context"));
        }
        if get_u64(input)? as usize != self.previous.len() {
            return Err(bad("n-gram width"));
        }
        for slot in self.previous.iter_mut() {
            *slot = get_u64(input)? as u32;
        }
        if get_u64(input)? as usize != self.layers.len() {
            return Err(bad("layer count"));
        }
        for (block, layer) in self.layers.iter_mut().enumerate() {
            match (get_u64(input)?, layer) {
                (0, LayerState::Attention(state)) => state.load(input)?,
                (1, LayerState::Delta(state)) => state.load(input, &mut self.reader, block as u32)?,
                _ => return Err(bad("layer kind")),
            }
        }
        self.ple.load(input)?;
        self.position = position;
        // Optional RoPE trailer; older snapshots are text only.
        let mut tag = [0u8; 8];
        match input.read_exact(&mut tag) {
            Ok(()) if &tag == snapshot::ROPE_TAG => {
                let next = get_u64(input)? as u32;
                let count = get_u64(input)? as usize;
                let flat = snapshot::get_f32s(input)?;
                if count != position || flat.len() != count * 3 {
                    return Err(bad("RoPE table"));
                }
                self.ropes = flat.chunks_exact(3).map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()]).collect();
                self.rope_next = next;
            }
            Ok(()) => return Err(bad("unknown trailer")),
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                self.ropes = (0..position as u32).map(|p| [p; 3]).collect();
                self.rope_next = position as u32;
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }

    /// Latency round: an in-memory checkpoint of the sequence as it is now.
    /// Attention layers only record their cache lengths (KV caches are
    /// append-only, so going back is a truncation); DeltaNet blocks, whose
    /// recurrent state cannot be rewound, are copied (~2 MiB each, about
    /// 64 MiB in all). `restore_checkpoint` returns the sequence exactly to
    /// this point as long as the tokens before it were not replaced (a
    /// `reset`, `load_state` or an earlier restore below this position).
    pub fn checkpoint(&mut self) -> io::Result<Checkpoint> {
        self.scratch.moe.flush_victims(&mut self.reader)?;
        if self.needs_reset || self.position == 0 {
            return Err(io::Error::other("no committed sequence to checkpoint"));
        }
        if self.media.is_some() || self.batch_undo.is_some() {
            return Err(io::Error::other("a picture or verify pass is in flight"));
        }
        let mut attention = Vec::new();
        let mut delta = Vec::new();
        for (block, layer) in self.layers.iter().enumerate() {
            match layer {
                LayerState::Attention(state) => attention.push((block, state.mark())),
                LayerState::Delta(state) => {
                    let mut bytes = Vec::new();
                    state.save_light(&mut bytes, &mut self.reader, block as u32)?;
                    delta.push((block, bytes));
                }
            }
        }
        let mut ple = Vec::new();
        self.ple.save(&mut ple)?;
        let bytes = delta.iter().map(|(_, b)| b.len()).sum::<usize>() + ple.len();
        Ok(Checkpoint {
            position: self.position,
            previous: self.previous,
            rope_next: self.rope_next,
            attention,
            delta,
            ple,
            bytes,
        })
    }

    /// Return the sequence to `checkpoint`. The caller guarantees the tokens
    /// before `checkpoint.position()` are the ones it was taken after. On an
    /// error the sequence is reset (empty), never half restored.
    pub fn restore_checkpoint(&mut self, checkpoint: &Checkpoint) -> io::Result<()> {
        let result = self.read_checkpoint(checkpoint);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn read_checkpoint(&mut self, checkpoint: &Checkpoint) -> io::Result<()> {
        self.scratch.moe.flush_victims(&mut self.reader)?;
        if checkpoint.position == 0
            || checkpoint.position > self.position
            || self.ropes.len() < checkpoint.position
        {
            return Err(io::Error::other("checkpoint is not behind the current sequence"));
        }
        // Round 11: a checkpoint read from a file is checked against this
        // sequence first (every layer kind matches and every mark lies inside
        // its cache), so a mismatched record is refused before anything changes.
        for (block, mark) in &checkpoint.attention {
            match self.layers.get(*block) {
                Some(LayerState::Attention(state)) if state.fits(mark) => {}
                _ => return Err(io::Error::other("checkpoint does not fit this sequence")),
            }
        }
        for (block, _) in &checkpoint.delta {
            if !matches!(self.layers.get(*block), Some(LayerState::Delta(_))) {
                return Err(io::Error::other("checkpoint does not fit this sequence"));
            }
        }
        if checkpoint.attention.len() + checkpoint.delta.len() != self.layers.len() {
            return Err(io::Error::other("checkpoint layer count"));
        }
        self.batch_undo = None;
        self.scratch.moe.lane_uses.clear();
        for (block, mark) in &checkpoint.attention {
            match &mut self.layers[*block] {
                LayerState::Attention(state) => state.restore(mark),
                LayerState::Delta(_) => return Err(io::Error::other("checkpoint layer kind")),
            }
        }
        for (block, bytes) in &checkpoint.delta {
            match &mut self.layers[*block] {
                LayerState::Delta(state) => {
                    let mut input: &[u8] = bytes;
                    state.load_light(&mut input, &mut self.reader, *block as u32)?;
                }
                LayerState::Attention(_) => return Err(io::Error::other("checkpoint layer kind")),
            }
        }
        let mut input: &[u8] = &checkpoint.ple;
        self.ple.load(&mut input)?;
        self.position = checkpoint.position;
        self.previous = checkpoint.previous;
        self.ropes.truncate(checkpoint.position);
        self.rope_next = checkpoint.rope_next;
        self.media = None;
        self.needs_reset = false;
        // DFlash 2 context rows after the checkpoint are gone; the drafter
        // starts over from the rows logged from here on.
        self.tap_log.clear();
        self.tap_first = self.position;
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.reset();
        }
        Ok(())
    }

    /// Start a new sequence, retaining the immutable weight cache and scratch capacity.
    pub fn reset(&mut self) {
        // A failed wait disables CUDA in the reader; the sequence restarts anyway.
        let _ = self.scratch.moe.flush_victims(&mut self.reader);
        for layer in &mut self.layers {
            match layer {
                LayerState::Delta(state) => state.reset(),
                LayerState::Attention(state) => state.reset(),
            }
        }
        self.ple.reset();
        // r10.5: a prompt that ended in an error never reached a decode step;
        // close it so its scratch is freed and new allocations are tried.
        self.reader.abort_prefill();
        if self.reader.reset_gpu_state().is_err() {
            // CUDA is now disabled; the next sequence runs on the CPU.
        }
        self.previous.fill(exp::PLE_EOS);
        self.position = 0;
        self.ropes.clear();
        self.rope_next = 0;
        self.media = None;
        self.needs_reset = false;
        self.batch_undo = None;
        self.scratch.moe.lane_uses.clear();
        self.tap_log.clear();
        self.tap_first = 0;
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.reset();
        }
    }

    /// RoPE position of cache index `index`, assigning it (in order) on first use.
    fn assign_rope(&mut self, index: usize) -> [u32; 3] {
        while self.ropes.len() <= index {
            let at = self.ropes.len();
            let rope = match &self.media {
                Some(media) if (media.start..media.start + media.positions.len()).contains(&at) => {
                    media.positions[at - media.start]
                }
                _ => {
                    let p = self.rope_next;
                    self.rope_next += 1;
                    [p; 3]
                }
            };
            self.ropes.push(rope);
        }
        self.ropes[index]
    }

    /// Feed a picture: `embeds` holds `nx * ny` rows of the model width from
    /// the vision encoder, in row-major grid order. `pad` is the token the
    /// n-gram embedding sees at these positions (`<|image_pad|>`). Positions
    /// follow Qwen-VL M-RoPE: t = p0, h = p0 + row, w = p0 + col, and the next
    /// text token continues at p0 + max(nx, ny).
    pub fn advance_media(&mut self, pad: u32, embeds: Vec<f32>, nx: usize, ny: usize) -> io::Result<()> {
        self.scratch.moe.flush_victims(&mut self.reader)?;
        let count = nx * ny;
        if count == 0 || embeds.len() != count * WIDTH {
            return Err(bad_input("picture embeddings do not match the grid"));
        }
        if self.ropes.len() != self.position {
            return Err(io::Error::other("RoPE table out of step with the sequence"));
        }
        let p0 = self.rope_next;
        let positions = (0..count)
            .map(|i| [p0, p0 + (i / nx) as u32, p0 + (i % nx) as u32])
            .collect();
        self.media = Some(MediaRun { start: self.position, embeds, positions });
        let tokens = vec![pad; count];
        let result = if self.grouped_prefill.is_some() || count == 1 {
            self.advance_prompt(&tokens)
        } else {
            // The small batched path reads word embeddings itself; feed one by one.
            tokens.iter().try_for_each(|&token| self.advance(token))
        };
        self.media = None;
        result?;
        self.rope_next = p0 + nx.max(ny) as u32;
        Ok(())
    }

    /// Round 9: whether `forward_batch` can run now (GPU DeltaNet states,
    /// no picture in flight, CUDA active, no failed pass pending).
    pub fn batch_ready(&self) -> bool {
        !self.needs_reset
            && self.media.as_ref().is_none_or(|media| media.start + media.positions.len() <= self.position)
            && self.reader.has_gpu()
            && self.position > 0
            && self.layers.iter().all(|layer| match layer {
                LayerState::Delta(state) => state.on_gpu(),
                LayerState::Attention(_) => true,
            })
    }

    /// Draft-model interface: keep the block input hidden state of these
    /// blocks for every committed token (DFlash 2 reads 5 target layers).
    pub fn set_hidden_taps(&mut self, blocks: &[u32]) {
        self.taps = blocks.iter().copied().filter(|&b| b < exp::BLOCK_COUNT).collect();
        self.tap_values = vec![0.0; self.taps.len() * WIDTH];
        self.batch_taps.clear();
        self.tap_log.clear();
        self.tap_first = self.position;
    }

    /// Round 10: append tap rows for `count` committed tokens starting at
    /// cache index `first` (a gap restarts the log).
    fn log_taps(&mut self, first: usize, rows: &[f32], count: usize) {
        let per = self.taps.len() * WIDTH;
        if per == 0 || rows.len() < count * per {
            return;
        }
        if self.tap_first + self.tap_log.len() / per != first {
            self.tap_log.clear();
            self.tap_first = first;
        }
        self.tap_log.extend_from_slice(&rows[..count * per]);
        // Never keep more than the drafter's window of rows waiting.
        let limit = 4096 * per;
        if self.tap_log.len() > limit {
            let drop = (self.tap_log.len() - limit) / per;
            self.tap_log.drain(..drop * per);
            self.tap_first += drop;
        }
    }

    /// Round 10: load the DFlash 2 drafter onto the GPU and start tapping
    /// its target layers. False (nothing loaded) without CUDA or VRAM.
    pub fn dflash_load(&mut self, path: &std::path::Path) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        {
            self.dflash = None;
            let loaded = dflash::DFlash::load(&mut self.reader, path).inspect_err(|_| {
                // Give back the matrices uploaded before the failure.
                if let Some(backend) = self.reader.backend() {
                    backend.dflash_free();
                }
            });
            let Some(drafter) = loaded? else {
                return Ok(false);
            };
            self.dflash = Some(Box::new(drafter));
            self.set_hidden_taps(&dflash::TAP_BLOCKS);
            Ok(true)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = path;
            Ok(false)
        }
    }

    /// Probability the drafter gives each token of its last draft (softmax
    /// over the scores of the candidates it compared), in draft order.
    pub fn dflash_confidence(&self) -> &[f32] {
        #[cfg(feature = "cuda")]
        if let Some(drafter) = &self.dflash {
            return &drafter.confidence;
        }
        &[]
    }

    pub fn dflash_loaded(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_counters(&self) -> Option<DFlashCounters> {
        self.dflash.as_ref().map(|d| d.counters)
    }

    /// Round 10: free the drafter (and stop tapping).
    pub fn dflash_unload(&mut self) {
        if self.dflash.take().is_some() {
            #[cfg(feature = "cuda")]
            if let Some(backend) = self.reader.backend() {
                backend.dflash_free();
            }
            self.set_hidden_taps(&[]);
        }
    }

    /// Round 10: draft up to `want` tokens that would follow `anchor` (the
    /// token about to be fed at the current position). Commits the tap rows
    /// of tokens decoded since the last call first. Returns 0 without
    /// context or drafter.
    pub fn dflash_draft(&mut self, anchor: u32, want: usize, out: &mut Vec<u32>) -> io::Result<usize> {
        out.clear();
        #[cfg(feature = "cuda")]
        {
            // Nothing to draft now: let the rows wait and commit them in one
            // GPU call (64 rows at most per native commit) instead of one
            // round trip per plain step.
            if want == 0 && self.tap_log.len() < 64 * self.taps.len().max(1) * WIDTH {
                return Ok(0);
            }
            let Some(mut drafter) = self.dflash.take() else { return Ok(0) };
            let result = (|| {
                let mut rows = std::mem::take(drafter.taps_buffer());
                let (first, count) = self.take_tap_rows(&mut rows);
                *drafter.taps_buffer() = rows;
                drafter.commit(&mut self.reader, first, count)?;
                let position = self.position;
                drafter.draft(&mut self.reader, &self.pool, anchor, position, want.min(dflash::BLOCK - 1), out)
            })();
            self.dflash = Some(drafter);
            match result {
                Ok(n) => Ok(n),
                Err(error) => {
                    // A drafter failure never stops decoding.
                    eprintln!("dflash: draft failed: {error}");
                    out.clear();
                    Ok(0)
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (anchor, want);
            Ok(0)
        }
    }

    /// Round 10: hand the waiting tap rows to the caller: returns the cache
    /// index of the first row and the row count; `out` gets the rows.
    pub fn take_tap_rows(&mut self, out: &mut Vec<f32>) -> (usize, usize) {
        let per = self.taps.len() * WIDTH;
        out.clear();
        if per == 0 {
            return (self.position, 0);
        }
        std::mem::swap(out, &mut self.tap_log);
        let first = self.tap_first;
        let count = out.len() / per;
        self.tap_first = first + count;
        (first, count)
    }

    /// Hidden states captured at the tapped blocks by the last decode step
    /// (`taps.len() * 2048` floats, in `set_hidden_taps` order).
    pub fn hidden_taps(&self) -> &[f32] {
        &self.tap_values
    }

    /// Round 9 counters of the verify path.
    pub fn batch_counters(&self) -> BatchCounters {
        let mut counters = self.scratch.moe.batch;
        counters.snapshot_bytes = self.reader.snapshot_bytes() as u64;
        counters.hot_uploads = self.scratch.moe.hot.uploads;
        counters.hot_evictions = self.scratch.moe.hot.evictions;
        counters
    }

    /// Round 9 small-batch decode/verify. Consumes `tokens` (2..=8) as if each
    /// were passed to `forward_token` in order and writes their logits to
    /// `logits` (tokens.len() x vocabulary). Every lane runs the per-token
    /// decode kernels (DeltaNet, mixers, attention, routers) in causal order,
    /// layer by layer; the routed experts of all lanes are evaluated together
    /// (each expert read once, CPU rows shared, one GPU launch per layer) with
    /// per-lane arithmetic identical to a single step. Afterwards call
    /// `rollback_batch(keep)` to keep only the first `keep` tokens.
    /// Returns false (nothing changed) when the path is unavailable.
    /// Round 10 incremental prefill: feed a short follow-up prompt through
    /// the small-batch path (up to 8 tokens per pass, no output head, no
    /// prompt scratch or VRAM lending) instead of the grouped prompt tiles,
    /// whose fixed setup dominates for a few dozen tokens. Falls back to
    /// `advance_prompt` when the batch path is unavailable.
    pub fn advance_small(&mut self, tokens: &[u32]) -> io::Result<()> {
        let mut at = 0;
        let mut none = Vec::new();
        while at < tokens.len() {
            let n = (tokens.len() - at).min(MAX_BATCH_LANES);
            if n >= 2 {
                self.skip_head = true;
                let done = self.forward_batch(&tokens[at..at + n], &mut none);
                self.skip_head = false;
                if done? {
                    self.batch_undo = None;
                    self.scratch.moe.commit_lanes(usize::MAX);
                    at += n;
                    continue;
                }
                return self.advance_prompt(&tokens[at..]);
            }
            self.advance(tokens[at])?;
            at += 1;
        }
        Ok(())
    }

    pub fn forward_batch(&mut self, tokens: &[u32], logits: &mut [f32]) -> io::Result<bool> {
        let n = tokens.len();
        let vocab = self.vocab_size();
        if !(2..=MAX_BATCH_LANES).contains(&n) || (logits.len() != n * vocab && !self.skip_head) {
            return Err(bad_input("verify batch must hold 2..=8 tokens and their logits"));
        }
        if tokens.iter().any(|&token| u64::from(token) >= exp::VOCAB_SIZE) {
            return Err(bad_input("token ID is outside the checkpoint vocabulary"));
        }
        if self.position + n > self.context_limit || !self.batch_ready() {
            self.scratch.moe.batch.refused += 1;
            return Ok(false);
        }
        self.scratch.moe.flush_victims(&mut self.reader)?;
        // A prompt's tile scratch (and lent VRAM) is given back first.
        self.reader.end_prefill();
        // Reserve every snapshot before any state changes.
        for block in 0..exp::BLOCK_COUNT {
            if matches!(self.layers[block as usize], LayerState::Delta(_))
                && !self.reader.ensure_snapshots(block, if self.verify_journal { 1 } else { n - 1 })?
            {
                self.scratch.moe.batch.refused += 1;
                return Ok(false);
            }
        }
        if self.batch_undo.take().is_some() {
            // The previous pass was never rolled back: all its lanes stand.
            self.scratch.moe.commit_lanes(usize::MAX);
        }
        self.scratch.moe.lane_uses.clear();
        self.needs_reset = true;
        #[cfg(feature = "cuda")]
        for _ in 0..n {
            self.reader.begin_token();
        }
        let start = self.position;
        let mut undo = BatchUndo {
            start,
            lanes: n,
            previous: Vec::with_capacity(n),
            rope_next: Vec::with_capacity(n),
            attention: Vec::new(),
            delta: Vec::new(),
            ple: Vec::with_capacity(n),
        };
        // Lane histories and RoPE positions, assigned in order.
        let mut histories = Vec::with_capacity(n);
        let mut previous = self.previous;
        for (lane, &token) in tokens.iter().enumerate() {
            histories.push(previous);
            self.assign_rope(start + lane);
            undo.rope_next.push(self.rope_next);
            previous.rotate_right(1);
            previous[0] = token;
            undo.previous.push(previous);
        }
        if self.verify_journal {
            let path = self.reader.model_path();
            if let Some(prefetch) = self.ple_prefetch.get_or_insert_with(|| ple::RowPrefetch::new(path)) {
                prefetch.start_lanes(&self.reader, tokens, &histories)?;
            }
        }
        self.batch_mode = true;
        self.scratch.moe.in_lanes = true;
        let result = self.batch_layers(tokens, &histories, &mut undo, logits);
        self.scratch.moe.in_lanes = false;
        self.batch_mode = false;
        result?;
        self.previous = previous;
        self.position = start + n;
        self.needs_reset = false;
        self.decoded += n as u64;
        self.scratch.moe.batch.passes += 1;
        self.scratch.moe.batch.lanes += n as u64;
        if !self.taps.is_empty() && self.verify_journal {
            let rows = std::mem::take(&mut self.batch_taps);
            self.log_taps(start, &rows, n);
            self.batch_taps = rows;
        }
        self.batch_undo = Some(Box::new(undo));
        Ok(true)
    }

    fn batch_layers(
        &mut self,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
        undo: &mut BatchUndo,
        logits: &mut [f32],
    ) -> io::Result<()> {
        let n = tokens.len();
        let start = undo.start;
        let mut lanes = std::mem::take(&mut self.lanes);
        lanes.streams.resize_with(n, || vec![0.0; WIDE]);
        lanes.hidden.resize(n * WIDTH, 0.0);
        lanes.branch.resize(n * WIDTH, 0.0);
        lanes.injects.resize(n, [0.0; STREAMS]);
        lanes.routes.clear();
        let result = (|| {
            for (lane, &token) in tokens.iter().enumerate() {
                std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                let seeded = self.seed_streams(token, start + lane, None);
                std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                seeded?;
            }
            for block in 0..exp::BLOCK_COUNT {
                let index = block as usize;
                let is_delta = matches!(self.layers[index], LayerState::Delta(_));
                let mut cursors = Vec::new();
                let mut marks = Vec::new();
                lanes.routes.clear();
                if self.verify_journal {
                    self.tile_block(block, tokens, histories, undo, &mut lanes)?;
                } else {
                for lane in 0..n {
                    std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                    let step = (|| -> io::Result<LaneRoute> {
                        if block == exp::PLE_LAYER {
                            undo.ple.push(self.ple.checkpoint());
                        }
                        self.attention_side(block, tokens[lane], start + lane, histories[lane], None)
                            .map_err(|error| io::Error::new(error.kind(), format!("block {block}: {error}")))?;
                        match &mut self.layers[index] {
                            LayerState::Delta(state) => {
                                if !state.on_gpu() {
                                    return Err(io::Error::other("verify: DeltaNet state left the GPU"));
                                }
                                cursors.push(state.cursor());
                                if lane + 1 < n && !self.reader.delta_snapshot(block, lane)? {
                                    return Err(io::Error::other("verify: DeltaNet snapshot failed"));
                                }
                            }
                            LayerState::Attention(state) => marks.push(state.mark()),
                        }
                        let started = Instant::now();
                        let fused = {
                            let work = &mut self.scratch;
                            work.moe.route_with_mixer(&mut self.reader, block, &work.streams, &mut work.hidden)?
                        };
                        let inject = match fused {
                            Some(inject) => {
                                profile::add(Phase::Mixer, started);
                                inject
                            }
                            None => self.ffn_input(block)?,
                        };
                        lanes.injects[lane] = inject;
                        lanes.hidden[lane * WIDTH..(lane + 1) * WIDTH].copy_from_slice(&self.scratch.hidden);
                        let work = &mut self.scratch;
                        work.moe.lane_route(&mut self.reader, block, &work.hidden)
                    })();
                    std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                    lanes.routes.push(step?);
                }
                if is_delta {
                    undo.delta.push((index, cursors));
                } else {
                    undo.attention.push((index, marks));
                }
                }
                self.scratch.moe.apply_lanes(
                    &mut self.reader,
                    &self.pool,
                    block,
                    &lanes.hidden,
                    &lanes.routes,
                    &mut lanes.branch,
                )?;
                for lane in 0..n {
                    let streams = &mut lanes.streams[lane];
                    add_residual(streams, &lanes.branch[lane * WIDTH..(lane + 1) * WIDTH], lanes.injects[lane]);
                    check_finite(streams, "non-finite residual")?;
                }
            }
            if self.skip_head {
                return Ok(());
            }
            // Output head: per-lane mixer, then one pass over the head weights.
            let mixer = Mixer {
                norm: self.reader.tensor("output_hc_norm.weight")?,
                down: self.reader.tensor("output_hc_down.weight")?,
                up: self.reader.tensor("output_hc_up.weight")?,
                mixes_residual: false,
            };
            for lane in 0..n {
                std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                let mixed = mixer.apply(&mut self.reader, &mut self.scratch);
                std::mem::swap(&mut self.scratch.streams, &mut lanes.streams[lane]);
                mixed?;
                lanes.hidden[lane * WIDTH..(lane + 1) * WIDTH].copy_from_slice(&self.scratch.hidden);
            }
            let started = Instant::now();
            if !self.reader.output_lanes(&lanes.hidden, n, logits)? {
                let vocab = logits.len() / n;
                for lane in 0..n {
                    self.reader.output(
                        &self.pool,
                        &lanes.hidden[lane * WIDTH..(lane + 1) * WIDTH],
                        &mut logits[lane * vocab..(lane + 1) * vocab],
                    )?;
                }
            }
            profile::add(Phase::Output, started);
            check_finite(logits, "non-finite output logits")
        })();
        self.lanes = lanes;
        result
    }

    /// Round 10 verify: one block for all lanes as GPU tiles. DeltaNet
    /// blocks run the attention mixer, the recurrence (tokens in order, its
    /// inputs journaled for rollback) and the FFN mixer in one call;
    /// attention blocks run both mixers as tiles and `attention::State::lanes`
    /// in between. Every GEMM uses the exact kernels, whose per-token sums
    /// equal the single-token matvec. Router logits of all lanes come from one
    /// more exact tile. Leaves FFN inputs, injections and routes in `lanes`.
    fn tile_block(
        &mut self,
        block: u32,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
        undo: &mut BatchUndo,
        lanes: &mut LaneScratch,
    ) -> io::Result<()> {
        let n = tokens.len();
        let index = block as usize;
        let start = undo.start;
        if block == exp::PLE_LAYER {
            let mut rows = std::mem::take(&mut lanes.ple_rows);
            let result = self.apply_ple_tile(block, tokens, histories, &mut rows, &mut lanes.streams, Some(&mut undo.ple));
            lanes.ple_rows = rows;
            result?;
        }
        lanes.packed.clear();
        for streams in &lanes.streams[..n] {
            lanes.packed.extend_from_slice(streams);
        }
        lanes.tile_inject.resize(n * STREAMS, 0.0);
        let tap = self.taps.iter().position(|&tap| tap == block);
        match &self.layers[index] {
            LayerState::Delta(state) => {
                let cursor = state.cursor();
                if !self.reader.delta_snapshot(block, 0)? {
                    return Err(io::Error::other("verify: initial DeltaNet snapshot failed"));
                }
                let started = Instant::now();
                if !self.reader.delta_tile_gpu(
                    block,
                    cursor,
                    n,
                    EPS,
                    &mut lanes.packed,
                    &mut lanes.hidden,
                    &mut lanes.tile_inject,
                    true,
                )? {
                    return Err(io::Error::other("verify: DeltaNet tile unavailable"));
                }
                profile::add(Phase::Delta, started);
                if let Some(at) = tap {
                    lanes.attn_hidden.resize(n * WIDTH, 0.0);
                    self.reader.tile_hidden_gpu(n, 0, n, &mut lanes.attn_hidden)?;
                    self.tap_lanes(at, &lanes.attn_hidden, n);
                }
                if let LayerState::Delta(state) = &mut self.layers[index] {
                    state.set_cursor((cursor + n) % (TAPS - 1));
                }
                undo.delta.push((index, vec![cursor]));
                for lane in 0..n {
                    lanes.streams[lane].copy_from_slice(&lanes.packed[lane * WIDE..(lane + 1) * WIDE]);
                }
            }
            LayerState::Attention(_) => {
                let started = Instant::now();
                lanes.attn_hidden.resize(n * WIDTH, 0.0);
                let mixed = self.reader.exact_gemm_gpu(true)? && {
                    let done = self.reader.mixer_tile_gpu(
                        block,
                        "attn",
                        n,
                        EPS,
                        &lanes.packed,
                        &mut lanes.attn_hidden,
                        &mut lanes.tile_inject,
                    );
                    self.reader.exact_gemm_gpu(false)?;
                    done?
                };
                if !mixed {
                    return Err(io::Error::other("verify: attention mixer tile unavailable"));
                }
                profile::add(Phase::Mixer, started);
                if let Some(at) = tap {
                    self.tap_lanes(at, &lanes.attn_hidden, n);
                }
                let started = Instant::now();
                lanes.branch.resize(n * WIDTH, 0.0);
                let LayerState::Attention(state) = &mut self.layers[index] else { unreachable!() };
                if !state.lanes(
                    &mut self.reader,
                    &self.pool,
                    block,
                    start,
                    &self.ropes,
                    n,
                    &lanes.attn_hidden,
                    &mut lanes.branch,
                    &mut self.scratch.attention,
                    &mut lanes.attention,
                    &mut lanes.marks,
                )? {
                    return Err(io::Error::other("verify: attention projection tile unavailable"));
                }
                profile::add(Phase::Attention, started);
                undo.attention.push((index, std::mem::take(&mut lanes.marks)));
                for lane in 0..n {
                    let mut inject = [0.0; STREAMS];
                    inject.copy_from_slice(&lanes.tile_inject[lane * STREAMS..(lane + 1) * STREAMS]);
                    add_residual(&mut lanes.streams[lane], &lanes.branch[lane * WIDTH..(lane + 1) * WIDTH], inject);
                }
                lanes.packed.clear();
                for streams in &lanes.streams[..n] {
                    lanes.packed.extend_from_slice(streams);
                }
                let started = Instant::now();
                let mixed = self.reader.exact_gemm_gpu(true)? && {
                    let done = self.reader.mixer_tile_gpu(
                        block,
                        "ffn",
                        n,
                        EPS,
                        &lanes.packed,
                        &mut lanes.hidden,
                        &mut lanes.tile_inject,
                    );
                    self.reader.exact_gemm_gpu(false)?;
                    done?
                };
                if !mixed {
                    return Err(io::Error::other("verify: FFN mixer tile unavailable"));
                }
                profile::add(Phase::Mixer, started);
            }
        }
        for lane in 0..n {
            lanes.injects[lane].copy_from_slice(&lanes.tile_inject[lane * STREAMS..(lane + 1) * STREAMS]);
        }
        // Routers of all lanes in one exact tile: this block's router and
        // shared-expert gate, plus the next block's router for prefetching.
        let started = Instant::now();
        let experts = exp::EXPERT_COUNT as usize;
        let predict = self.scratch.moe.prefetch && block + 1 < exp::BLOCK_COUNT;
        let mut tensors = vec![
            self.reader.layer(block, "ffn_gate_inp.weight")?,
            self.reader.layer(block, "ffn_gate_inp_shexp.weight")?,
        ];
        if predict {
            tensors.push(self.reader.layer(block + 1, "ffn_gate_inp.weight")?);
        }
        let row = experts + 1 + if predict { experts } else { 0 };
        lanes.router.resize(n * row, 0.0);
        let tiled = self.reader.exact_gemm_gpu(true)? && {
            let done = self.reader.project_tile_gpu(&tensors, n, &lanes.hidden, &mut lanes.router);
            self.reader.exact_gemm_gpu(false)?;
            done?
        };
        lanes.routes.clear();
        if tiled {
            for lane in 0..n {
                let values = &lanes.router[lane * row..(lane + 1) * row];
                lanes.routes.push(LaneRoute {
                    logits: values[..experts].to_vec(),
                    shared: values[experts],
                    next: predict.then(|| values[experts + 1..].to_vec()),
                });
            }
            profile::add(Phase::Router, started);
        } else {
            for lane in 0..n {
                let route =
                    self.scratch.moe.lane_route(&mut self.reader, block, &lanes.hidden[lane * WIDTH..(lane + 1) * WIDTH])?;
                lanes.routes.push(route);
            }
        }
        Ok(())
    }

    /// Round 10: tap rows of a grouped prompt tile (DeltaNet tap blocks run
    /// as GPU tiles; their attention-side mixer output is downloaded here).
    /// Only while a drafter is loaded. Rows go into `prompt_taps`
    /// ([lane][tap][2048]); `flush_prompt_taps` logs them once the tile is
    /// committed. A block whose rows are missing leaves zeros, and then the
    /// tile is not logged (the drafter restarts its context instead).
    pub(super) fn prompt_tap(&mut self, block: u32, lanes: usize) -> io::Result<()> {
        if self.dflash.is_none() {
            return Ok(());
        }
        let Some(at) = self.taps.iter().position(|&tap| tap == block) else { return Ok(()) };
        let taps = self.taps.len();
        // Only the drafter's window of rows is ever used.
        let first = lanes.saturating_sub(4096);
        let count = lanes - first;
        if self.prompt_taps.len() != lanes * taps * WIDTH {
            self.prompt_taps.clear();
            self.prompt_taps.resize(lanes * taps * WIDTH, 0.0);
            self.prompt_tap_mask = 0;
        }
        let mut rows = std::mem::take(&mut self.prompt_tap_rows);
        rows.resize(count * WIDTH, 0.0);
        let fetched = self.reader.tile_hidden_gpu(lanes, first, count, &mut rows);
        if fetched.is_ok() {
            for lane in 0..count {
                let dst = ((first + lane) * taps + at) * WIDTH;
                self.prompt_taps[dst..dst + WIDTH].copy_from_slice(&rows[lane * WIDTH..(lane + 1) * WIDTH]);
            }
            self.prompt_tap_mask |= 1 << at;
        }
        self.prompt_tap_rows = rows;
        // A failed download only costs drafter context, never decoding.
        if let Err(error) = fetched {
            eprintln!("dflash: prompt tap download failed: {error}");
        }
        Ok(())
    }

    /// Log the tap rows of a committed grouped prompt tile (all taps present).
    pub(super) fn flush_prompt_taps(&mut self, start: usize, lanes: usize) {
        let taps = self.taps.len();
        if self.dflash.is_none() || taps == 0 {
            return;
        }
        let complete = self.prompt_tap_mask == (1u32 << taps) - 1 && self.prompt_taps.len() == lanes * taps * WIDTH;
        if complete {
            let rows = std::mem::take(&mut self.prompt_taps);
            let first = lanes.saturating_sub(4096);
            self.log_taps(start + first, &rows[first * taps * WIDTH..], lanes - first);
            self.prompt_taps = rows;
        }
        self.prompt_tap_mask = 0;
        self.prompt_taps.clear();
    }

    /// Round 10: record DFlash 2 tap rows of a verify pass (lane order).
    fn tap_lanes(&mut self, at: usize, hidden: &[f32], n: usize) {
        let taps = self.taps.len();
        if taps == 0 {
            return;
        }
        if self.batch_taps.len() != MAX_BATCH_LANES * taps * WIDTH {
            self.batch_taps = vec![0.0; MAX_BATCH_LANES * taps * WIDTH];
        }
        for lane in 0..n.min(MAX_BATCH_LANES) {
            let dst = (lane * taps + at) * WIDTH;
            self.batch_taps[dst..dst + WIDTH].copy_from_slice(&hidden[lane * WIDTH..(lane + 1) * WIDTH]);
        }
    }

    /// Round 9: keep the first `keep` tokens (1..=n) of the last verify pass
    /// and undo the rest: KV caches and pools are truncated, DeltaNet states
    /// come back from their VRAM snapshots, the PLE convolution rows and the
    /// n-gram history are restored. Afterwards the sequence is exactly as if
    /// only those `keep` tokens had been decoded.
    pub fn rollback_batch(&mut self, keep: usize) -> io::Result<()> {
        let Some(undo) = self.batch_undo.take() else {
            return Err(io::Error::other("no verify pass to roll back"));
        };
        let n = undo.lanes;
        if keep == 0 || keep > n || self.position != undo.start + n {
            self.needs_reset = true;
            return Err(bad_input("rollback outside the last verify pass"));
        }
        self.scratch.moe.commit_lanes(keep);
        if keep == n {
            return Ok(());
        }
        self.needs_reset = true;
        self.scratch.moe.flush_victims(&mut self.reader)?;
        let slot = keep - 1;
        for (index, cursors) in &undo.delta {
            let block = *index as u32;
            let cursor = if self.verify_journal {
                let start_cursor = cursors[0];
                if !self.reader.replay_delta(block, start_cursor, keep, EPS)? {
                    return Err(io::Error::other("verify: DeltaNet journal replay failed"));
                }
                (start_cursor + keep) % (TAPS - 1)
            } else {
                if !self.reader.delta_restore(block, slot)? {
                    return Err(io::Error::other("verify: DeltaNet restore failed"));
                }
                cursors[slot]
            };
            if let LayerState::Delta(state) = &mut self.layers[*index] {
                state.set_cursor(cursor);
            }
        }
        for (index, marks) in &undo.attention {
            if let LayerState::Attention(state) = &mut self.layers[*index] {
                // Mark taken after lane `slot`'s KV append.
                state.restore(&marks[slot]);
            }
        }
        for saved in undo.ple[keep..].iter().rev() {
            self.ple.undo(saved);
        }
        self.position = undo.start + keep;
        self.previous = undo.previous[slot];
        self.ropes.truncate(self.position);
        self.rope_next = undo.rope_next[slot];
        self.decoded -= (n - keep) as u64;
        self.needs_reset = false;
        self.scratch.moe.batch.rollbacks += 1;
        self.scratch.moe.batch.rolled_back_tokens += (n - keep) as u64;
        // Tap rows of dropped lanes go too.
        let per = self.taps.len() * WIDTH;
        if per > 0 && self.tap_first <= self.position {
            let keep_rows = self.position - self.tap_first;
            self.tap_log.truncate(keep_rows.min(self.tap_log.len() / per) * per);
        }
        Ok(())
    }

    /// Round 9: free the VRAM of the verify snapshots (speculation off).
    pub fn drop_batch_snapshots(&mut self) {
        self.batch_undo = None;
        self.reader.drop_snapshots();
        self.verify_journal = false;
    }

    fn step(
        &mut self,
        token: u32,
        logits: Option<&mut [f32]>,
        prepared: Option<prefill::Prepared<'_>>,
    ) -> io::Result<()> {
        if self.needs_reset {
            return Err(io::Error::other("call reset after a failed forward pass"));
        }
        if token as u64 >= exp::VOCAB_SIZE {
            return Err(bad_input("token ID is outside the checkpoint vocabulary"));
        }
        if self.position >= self.context_limit {
            return Err(bad_input("sequence reached the configured context limit"));
        }

        // A read or arithmetic failure may occur after a layer has updated its cache.
        // A successful step is the only path that commits the token or clears this flag.
        self.needs_reset = true;
        if self.batch_undo.take().is_some() {
            self.scratch.moe.commit_lanes(usize::MAX);
        }
        let logits_wanted = logits.is_some();
        if prepared.is_none() {
            self.reader.end_prefill();
        }
        #[cfg(feature = "cuda")]
        self.reader.begin_token();
        self.assign_rope(self.position);
        self.evaluate(token, logits, prepared)?;
        self.previous.rotate_right(1);
        self.previous[0] = token;
        if !self.taps.is_empty() {
            let row = std::mem::take(&mut self.tap_values);
            self.log_taps(self.position, &row, 1);
            self.tap_values = row;
        }
        self.position += 1;
        self.needs_reset = false;
        if logits_wanted {
            self.decoded += 1;
            if self.decoded % 256 == 0 {
                if let Some(path) = hot_experts_path() {
                    if let Err(error) = self.scratch.moe.store.save_hot(&path) {
                        eprintln!("hot experts: save failed: {error}");
                    }
                }
            }
        }
        Ok(())
    }

    fn evaluate(
        &mut self,
        token: u32,
        logits: Option<&mut [f32]>,
        prepared: Option<prefill::Prepared<'_>>,
    ) -> io::Result<()> {
        if prepared.is_none() {
            let prefetch = self
                .ple_prefetch
                .get_or_insert_with(|| ple::RowPrefetch::new(self.reader.model_path()));
            if let Some(prefetch) = prefetch {
                prefetch.start(&self.reader, token, self.previous)?;
            }
        }
        let first_inject = self.seed_streams(token, self.position, prepared)?;
        for block in 0..exp::BLOCK_COUNT {
            let prepared = if block == 0 { first_inject } else { None };
            self.layer(block, token, prepared)
                .map_err(|error| io::Error::new(error.kind(), format!("block {block}: {error}")))?;
        }

        if let Some(logits) = logits {
            let mixer = Mixer {
                norm: self.reader.tensor("output_hc_norm.weight")?,
                down: self.reader.tensor("output_hc_down.weight")?,
                up: self.reader.tensor("output_hc_up.weight")?,
                mixes_residual: false,
            };
            mixer.apply(&mut self.reader, &mut self.scratch)?;
            let started = Instant::now();
            self.reader.output(&self.pool, &self.scratch.hidden, logits)?;
            profile::add(Phase::Output, started);
            check_finite(logits, "non-finite output logits")?;
        }
        Ok(())
    }

    fn seed_streams(
        &mut self,
        token: u32,
        index: usize,
        prepared: Option<prefill::Prepared<'_>>,
    ) -> io::Result<Option<[f32; STREAMS]>> {
        let streams = &mut self.scratch.streams;
        let media_row = self.media.as_ref().and_then(|media| {
            let row = index.checked_sub(media.start)?;
            (row < media.positions.len()).then(|| &media.embeds[row * WIDTH..(row + 1) * WIDTH])
        });
        let first_inject = if let Some(row) = media_row {
            streams[..WIDTH].copy_from_slice(row);
            None
        } else if let Some(first) = prepared {
            streams[..WIDTH].copy_from_slice(first.embedding);
            self.scratch.hidden.copy_from_slice(first.hidden);
            Some(first.inject)
        } else {
            self.reader
                .embedding("token_embd.weight", u64::from(token), &mut streams[..WIDTH])?;
            None
        };
        for index in 1..STREAMS {
            streams.copy_within(..WIDTH, index * WIDTH);
        }

        Ok(first_inject)
    }

    fn layer(
        &mut self,
        block: u32,
        token: u32,
        prepared_inject: Option<[f32; STREAMS]>,
    ) -> io::Result<()> {
        self.attention_side(block, token, self.position, self.previous, prepared_inject)?;
        let started = Instant::now();
        let fused = {
            let work = &mut self.scratch;
            work.moe
                .route_with_mixer(&mut self.reader, block, &work.streams, &mut work.hidden)?
        };
        let inject = match fused {
            Some(inject) => {
                profile::add(Phase::Mixer, started);
                inject
            }
            None => self.ffn_input(block)?,
        };
        let work = &mut self.scratch;
        work.moe.apply(&mut self.reader, &self.pool, block, &work.hidden, &mut work.branch)?;
        add_residual(&mut work.streams, &work.branch, inject);
        check_finite(&work.streams, "non-finite residual")
    }

    fn attention_side(
        &mut self,
        block: u32,
        token: u32,
        position: usize,
        previous: [u32; exp::PLE_NGRAM - 1],
        prepared_inject: Option<[f32; STREAMS]>,
    ) -> io::Result<()> {
        self.apply_ple(block, token, previous)?;
        if prepared_inject.is_none() {
            if let LayerState::Delta(state) = &mut self.layers[block as usize] {
                let started = Instant::now();
                let mut inject = [0.0; STREAMS];
                let work = &mut self.scratch;
                if state.try_fused(
                    &mut self.reader,
                    block,
                    &work.streams,
                    &mut work.branch,
                    &mut inject,
                )? {
                    profile::add(Phase::Delta, started);
                    add_residual(&mut work.streams, &work.branch, inject);
                    if let Some(at) = self.taps.iter().position(|&tap| tap == block) {
                        self.reader.mixer_hidden_gpu(&mut self.tap_values[at * WIDTH..(at + 1) * WIDTH])?;
                    }
                    return Ok(());
                }
            }
        }
        let inject = if let Some(inject) = prepared_inject {
            inject
        } else {
            let started = Instant::now();
            let inject = Mixer::for_block(&self.reader, block, "attn")?
                .apply(&mut self.reader, &mut self.scratch)?;
            if block == 0 {
                profile::add(Phase::FirstMixer, started);
            }
            profile::add(Phase::Mixer, started);
            inject
        };
        if let Some(at) = self.taps.iter().position(|&tap| tap == block) {
            self.tap_values[at * WIDTH..(at + 1) * WIDTH].copy_from_slice(&self.scratch.hidden);
        }
        self.attention_branch(block, position, inject)
    }

    fn apply_ple(
        &mut self,
        block: u32,
        token: u32,
        previous: [u32; exp::PLE_NGRAM - 1],
    ) -> io::Result<()> {
        if block == exp::PLE_LAYER {
            let started = Instant::now();
            if self.batch_mode {
                self.ple.apply(&mut self.reader, block, token, previous, &mut self.scratch.streams)?;
            } else if let Some(Some(prefetch)) = self.ple_prefetch.as_mut() {
                self.ple.apply_prefetched(
                    &mut self.reader,
                    prefetch,
                    block,
                    token,
                    previous,
                    &mut self.scratch.streams,
                )?;
            } else {
                self.ple.apply(&mut self.reader, block, token, previous, &mut self.scratch.streams)?;
            }
            profile::add(Phase::Ple, started);
        }
        Ok(())
    }

    /// PLE for a whole prompt tile: all embedding rows are read in parallel
    /// first, then each lane's streams (swapped in by `lane_streams`) are updated
    /// in token order.
    fn apply_ple_tile(
        &mut self,
        block: u32,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
        embeddings: &mut Vec<f32>,
        streams: &mut [Vec<f32>],
        mut undo: Option<&mut Vec<(usize, Vec<f32>)>>,
    ) -> io::Result<()> {
        let started = Instant::now();
        let per = ple::State::TOKEN_FLOATS;
        embeddings.resize(tokens.len() * per, 0.0);
        // A verify pass started these reads before block 0 ran.
        let prefetched = undo.is_some()
            && match self.ple_prefetch.as_mut() {
                Some(Some(prefetch)) => prefetch.finish(embeddings)?,
                _ => false,
            };
        if !prefetched {
            let rows: Vec<u64> = tokens
                .iter()
                .zip(histories)
                .flat_map(|(&token, &previous)| ple::State::rows(token, previous))
                .collect();
            self.reader
                .embeddings_parallel(exp::PLE_TENSOR, &rows, exp::PLE_WIDTH as usize, embeddings)?;
        }
        // Key and value projections for the whole tile in one GPU call.
        let tensors = [
            self.reader.layer(block, "ple_key.weight")?,
            self.reader.layer(block, "ple_value.weight")?,
        ];
        let row = WIDE + WIDTH;
        let mut projected = vec![0.0; tokens.len() * row];
        // PLE's signed square root magnifies any rounding difference, so the
        // tile uses the warp GEMM kernels, whose sums equal the per-token GPU
        // matvec (NOVA_PLE_TILE=0 keeps the per-token path).
        let tiled = per == WIDTH
            && std::env::var("NOVA_PLE_TILE").map_or(true, |value| value != "0")
            && self.reader.exact_gemm_gpu(true)?
            && {
                let done =
                    self.reader
                        .project_tile_gpu(&tensors, tokens.len(), embeddings, &mut projected);
                self.reader.exact_gemm_gpu(false)?;
                done?
            };
        for (lane, stream) in streams.iter_mut().enumerate().take(tokens.len()) {
            if let Some(undo) = undo.as_deref_mut() {
                undo.push(self.ple.checkpoint());
            }
            if tiled {
                let (key, value) = projected[lane * row..(lane + 1) * row].split_at(WIDE);
                self.ple
                    .apply_projected(&mut self.reader, block, key, value, stream)?;
            } else {
                self.ple.apply_embedded(
                    &mut self.reader,
                    block,
                    &embeddings[lane * per..(lane + 1) * per],
                    stream,
                )?;
            }
        }
        profile::add(Phase::Ple, started);
        Ok(())
    }

    fn attention_branch(
        &mut self,
        block: u32,
        position: usize,
        inject: [f32; STREAMS],
    ) -> io::Result<()> {
        let rd = &mut self.reader;
        let work = &mut self.scratch;
        let pool = &self.pool;
        let started = Instant::now();
        match &mut self.layers[block as usize] {
            LayerState::Delta(state) => {
                state.apply(rd, pool, block, &work.hidden, &mut work.branch, &mut work.delta)?;
                profile::add(Phase::Delta, started);
            }
            LayerState::Attention(state) => {
                state.apply(
                    rd,
                    pool,
                    block,
                    position,
                    &self.ropes,
                    &work.hidden,
                    &mut work.branch,
                    &mut work.attention,
                )?;
                profile::add(Phase::Attention, started);
            }
        }
        add_residual(&mut work.streams, &work.branch, inject);
        Ok(())
    }

    fn ffn_input(&mut self, block: u32) -> io::Result<[f32; STREAMS]> {
        let started = Instant::now();
        let inject = Mixer::for_block(&self.reader, block, "ffn")?
            .apply(&mut self.reader, &mut self.scratch)?;
        profile::add(Phase::Mixer, started);
        Ok(inject)
    }
}

fn check_finite(values: &[f32], message: &'static str) -> io::Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        Err(io::Error::new(io::ErrorKind::InvalidData, message))
    } else {
        Ok(())
    }
}

struct Scratch {
    streams: Vec<f32>,
    hidden: Vec<f32>,
    branch: Vec<f32>,
    norm: Vec<f32>,
    gamma: Vec<f32>,
    gates: Vec<f32>,
    down: [f32; RANK + STREAMS],
    moe: MoeScratch,
    delta: delta::Scratch,
    attention: attention::Scratch,
}

impl Scratch {
    fn new(store: ExpertStore) -> Self {
        Self {
            streams: vec![0.0; WIDE],
            hidden: vec![0.0; WIDTH],
            branch: vec![0.0; WIDTH],
            norm: vec![0.0; WIDE],
            gamma: vec![0.0; WIDE],
            gates: vec![0.0; WIDE],
            down: [0.0; RANK + STREAMS],
            moe: MoeScratch::new(store),
            delta: delta::Scratch::new(),
            attention: attention::Scratch::new(),
        }
    }
}

struct Mixer<'a> {
    norm: &'a Tensor,
    down: &'a Tensor,
    up: &'a Tensor,
    mixes_residual: bool,
}

impl<'a> Mixer<'a> {
    fn for_block(reader: &Reader<'a>, block: u32, part: &str) -> io::Result<Self> {
        Ok(Self {
            norm: reader.layer(block, &format!("hc_{part}_norm.weight"))?,
            down: reader.layer(block, &format!("hc_{part}_down_inject.weight"))?,
            up: reader.layer(block, &format!("hc_{part}_up.weight"))?,
            mixes_residual: true,
        })
    }

    fn apply(&self, reader: &mut Reader<'_>, work: &mut Scratch) -> io::Result<[f32; STREAMS]> {
        let rows = if self.mixes_residual {
            RANK + STREAMS
        } else {
            RANK
        };
        let mut inject = [0.0; STREAMS];
        if reader.mixer_gpu(
            self.norm,
            self.down,
            self.up,
            rows,
            EPS,
            &work.streams,
            &mut work.hidden,
            &mut inject,
        )? {
            return Ok(inject);
        }
        reader.values(self.norm, &mut work.gamma)?;
        for ((stream, gamma), norm) in work
            .streams
            .chunks_exact(WIDTH)
            .zip(work.gamma.chunks_exact(WIDTH))
            .zip(work.norm.chunks_exact_mut(WIDTH))
        {
            rms_norm(stream, gamma, EPS, norm)?;
        }
        // Fused weights put the low-rank rows before the injection rows.
        let len = if self.mixes_residual {
            RANK + STREAMS
        } else {
            RANK
        };
        reader.project(self.down, 0, &work.norm, &mut work.down[..len])?;
        let mut inject = [0.0; STREAMS];
        for (multiplier, &raw) in inject.iter_mut().zip(&work.down[RANK..len]) {
            *multiplier = mixer_injection(raw);
        }
        for x in &mut work.down[..RANK] {
            *x = silu(*x / STREAMS as f32);
        }
        reader.project(self.up, 0, &work.down[..RANK], &mut work.gates)?;
        work.hidden.fill(0.0);
        for (stream, gates) in work
            .norm
            .chunks_exact(WIDTH)
            .zip(work.gates.chunks_exact(WIDTH))
        {
            for ((x, &value), &gate) in work.hidden.iter_mut().zip(stream).zip(gates) {
                *x += value * sigmoid(gate);
            }
        }
        for x in &mut work.hidden {
            *x /= STREAMS as f32;
        }
        Ok(inject)
    }
}

fn mixer_injection(raw: f32) -> f32 {
    2.0 * sigmoid(raw / STREAMS as f32)
}

fn add_residual(streams: &mut [f32], branch: &[f32], inject: [f32; STREAMS]) {
    for (stream, multiplier) in streams.chunks_exact_mut(WIDTH).zip(inject) {
        for (value, &update) in stream.iter_mut().zip(branch) {
            *value += update * multiplier;
        }
    }
}

struct MoeScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    intermediate: Vec<f32>,
    expert: Vec<f32>,
    resident_outputs: Vec<f32>,
    store: ExpertStore,
    cpu: CpuExperts,
    matrices: Vec<Matrices>,
    cpu_slots: Vec<usize>,
    cpu_experts: Vec<usize>,
    cpu_weights: Vec<f32>,
    requests: Vec<[FileRange; 3]>,
    predicted: Vec<usize>,
    prefetch: bool,
    /// NOVA_OVERLAP (default on): compute cached experts while misses are read.
    overlap: bool,
    /// NOVA_PIPELINE (default on, needs overlap): run down projections of
    /// ready experts and each late expert as soon as its read lands.
    pipeline: bool,
    loading: Vec<(usize, u32)>,
    /// NOVA_VRAM_VICTIM set: VRAM holds experts RAM evicts (no promotion churn).
    victim: bool,
    victims: Vec<(u32, usize, experts::Matrices)>,
    /// Victims whose VRAM copies are still running: their RAM slots are
    /// released by `flush_victims`, which runs before the store is used again.
    held: Vec<(u32, usize)>,
    /// Prefetch only this many of the next block's predicted experts (NOVA_PREFETCH_TOP).
    prefetch_top: usize,
    /// NOVA_PREDICT_STATS=1: the next block's predicted experts in rank order,
    /// and per rank how often the prediction was right.
    ranked: Vec<usize>,
    rank_stats: Option<[[u64; 2]; exp::EXPERT_USED as usize]>,
    /// NOVA_EXPERT_TRACE=<file>: every routed (block, expert) as two u16, for cache studies.
    trace: Option<std::io::BufWriter<std::fs::File>>,
    /// Router outputs computed together with the FFN mixer, used once.
    precomputed: bool,
    fused_router: Vec<f32>,
    hot: HotPlacement,
    /// Round 9 adaptive cache (NOVA_ADAPTIVE_CACHE): keep RAM shadows of
    /// VRAM-resident experts instead of freeing their slots.
    retain: bool,
    /// Round 10 NOVA_RAM_SHADOW_POLICY=auto: keep shadows only while free RAM
    /// stays above NOVA_SHADOW_FREE_MIB (default 2048); checked every 64 calls.
    shadow_auto: bool,
    shadow_check: u32,
    shadow_ok: bool,
    /// Round 9 VRAM lending restore budget per token (NOVA_LEND_RESTORE).
    restore_per_token: usize,
    restore_left: usize,
    /// Round 9 adaptive prefetch (NOVA_ADAPTIVE_PREFETCH): per-rank hit
    /// rates of the next-block prediction (decayed), and the confidence a
    /// rank needs to be prefetched.
    adaptive: Option<AdaptivePrefetch>,
    /// Round 9 two-layer-ahead prefetch (NOVA_PREFETCH_AHEAD=2).
    ahead: usize,
    /// Router outputs of block + 2 computed with the FFN mixer.
    ahead_logits: Vec<f32>,
    ahead_valid: bool,
    /// Set by `Forward::forward_batch` while its lanes run.
    in_lanes: bool,
    /// Round 9 verify path: counters and GPU lane outputs.
    batch: BatchCounters,
    lane_gpu: Vec<f32>,
    lane_masks: Vec<u32>,
    /// Round 10.3 (NOVA_SPEC_COMMIT_STATS, default on): expert picks of the
    /// draft lanes of the current verify pass, (lane, block, expert). They
    /// count as uses (hot placement frequency, saved hot list) only once the
    /// pass is committed and only for the lanes kept, so rejected drafts do
    /// not push useful experts out of VRAM.
    lane_uses: Vec<(u8, u32, u16)>,
    commit_stats: bool,
}

/// Round 9 master switch: NOVA_R9=1 turns on the Round 9 defaults (adaptive
/// cache, adaptive prefetch, two-layer-ahead prefetch, VRAM lending restore).
/// Each feature also has its own flag; `<flag>=0` turns one off.
fn r9_on() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("NOVA_R9").is_ok_and(|v| v == "1"))
}

fn r9_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => v == "1",
        Err(_) => r9_on(),
    }
}

/// Round 9 adaptive prefetch: per prediction rank, a decayed hit rate.
/// Ranks below the confidence threshold are not prefetched, so SSD bandwidth
/// goes to reads that tend to be used; ranks above it are, up to 8.
struct AdaptivePrefetch {
    hits: [f32; exp::EXPERT_USED as usize],
    /// Same for the two-layers-ahead prediction.
    hits2: [f32; exp::EXPERT_USED as usize],
    confidence: f32,
    /// Predictions waiting for their block: (target block, ranked experts, ahead).
    pending: Vec<(u32, Vec<usize>, bool)>,
}

impl AdaptivePrefetch {
    fn new() -> Self {
        Self {
            hits: [0.5; exp::EXPERT_USED as usize],
            hits2: [0.3; exp::EXPERT_USED as usize],
            confidence: std::env::var("NOVA_PREFETCH_CONF")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.35),
            pending: Vec::new(),
        }
    }

    /// Score the predictions made for `block` against what it selected.
    fn score(&mut self, block: u32, selected: &[usize]) {
        const DECAY: f32 = 0.02;
        let mut index = 0;
        while index < self.pending.len() {
            if self.pending[index].0 != block {
                index += 1;
                continue;
            }
            let (_, ranked, ahead) = self.pending.swap_remove(index);
            let table = if ahead { &mut self.hits2 } else { &mut self.hits };
            for (rank, expert) in ranked.iter().enumerate() {
                let hit = if selected.contains(expert) { 1.0 } else { 0.0 };
                table[rank] += DECAY * (hit - table[rank]);
            }
        }
        // A prediction whose block never came (a new prompt) is dropped.
        self.pending.retain(|entry| entry.0 > block);
    }

    /// How many top ranks clear the confidence threshold.
    fn depth(&self, ahead: bool) -> usize {
        let table = if ahead { &self.hits2 } else { &self.hits };
        table.iter().take_while(|&&rate| rate >= self.confidence).count()
    }
}

/// Round 8: frequency-aware GPU expert placement (NOVA_GPU_HOT, default on).
/// VRAM holds the experts with the highest decayed use count; an expert the
/// CPU just computed (so its bytes are in RAM) replaces the coldest VRAM
/// expert when it is clearly hotter. Only placement changes: every expert
/// is computed with the same kernels either way.
struct HotPlacement {
    /// None until the first MoE layer has seen the backend.
    on: Option<bool>,
    freq: Vec<f32>,
    inc: f32,
    /// Per-token growth of `inc` (decay half-life NOVA_GPU_HOT_HALFLIFE tokens).
    grow: f32,
    hyst: f32,
    /// Uploads allowed per token once VRAM is full / while it fills.
    per_token: usize,
    per_token_fill: usize,
    left: usize,
    full: bool,
    /// Experts this policy put in VRAM: (key, ranges).
    gpu: Vec<(u32, [FileRange; 3])>,
    /// Round 9: hot experts a prompt took out of VRAM (VRAM lending), to be
    /// put back from RAM after it, hottest first.
    lent: Vec<(u32, [FileRange; 3])>,
    restored: u64,
    /// NOVA_VRAM_LENDING=1 (or NOVA_R9=1): record and restore lent experts.
    collect_lent: bool,
    uploads: u64,
    evictions: u64,
    tokens: u64,
}

impl HotPlacement {
    fn new() -> Self {
        let env = |name: &str, default: f32| {
            std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(default)
        };
        let half = env("NOVA_GPU_HOT_HALFLIFE", 300.0).max(1.0);
        Self {
            on: None,
            freq: vec![0.0; exp::BLOCK_COUNT as usize * exp::EXPERT_COUNT as usize],
            inc: 1.0,
            grow: 2f32.powf(1.0 / half),
            hyst: env("NOVA_GPU_HOT_HYST", 1.5),
            per_token: env("NOVA_GPU_HOT_UPLOADS", 2.0) as usize,
            per_token_fill: env("NOVA_GPU_HOT_FILL", 8.0) as usize,
            left: 0,
            full: false,
            gpu: Vec::new(),
            lent: Vec::new(),
            restored: 0,
            collect_lent: r9_flag("NOVA_VRAM_LENDING"),
            uploads: 0,
            evictions: 0,
            tokens: 0,
        }
    }

    fn begin_token(&mut self, reader: &Reader<'_>) {
        self.inc *= self.grow;
        if self.inc > 1e30 {
            for f in &mut self.freq {
                *f *= 1e-30;
            }
            self.inc *= 1e-30;
        }
        // Something else (a prompt's scratch) may have dropped experts.
        let before = self.gpu.len();
        let lent = &mut self.lent;
        let collect = self.collect_lent;
        self.gpu.retain(|entry| {
            let keep = reader.expert_resident(&entry.1);
            if !keep && collect && lent.len() < 4096 {
                lent.push(*entry);
            }
            keep
        });
        if self.lent.len() > 1 {
            let freq = &self.freq;
            self.lent.sort_by(|a, b| freq[b.0 as usize].total_cmp(&freq[a.0 as usize]));
            self.lent.dedup_by_key(|entry| entry.0);
        }
        self.tokens += 1;
        if self.gpu.len() < before || self.tokens % 64 == 0 {
            self.full = false;
        }
        self.left = if self.full { self.per_token } else { self.per_token_fill };
        if self.tokens % 500 == 0 && std::env::var_os("NOVA_GPU_HOT_LOG").is_some() {
            eprintln!("gpu hot: tokens {} resident {} uploads {} evictions {} full {} lent {} restored {}", self.tokens, self.gpu.len(), self.uploads, self.evictions, self.full, self.lent.len(), self.restored);
        }
    }

    /// Round 10.3: the decay clock of `count` committed draft tokens (their
    /// lanes ran in a verify pass, which ticked the clock once).
    fn advance(&mut self, count: usize) {
        for _ in 0..count {
            self.inc *= self.grow;
            if self.inc > 1e30 {
                for f in &mut self.freq {
                    *f *= 1e-30;
                }
                self.inc *= 1e-30;
            }
        }
        self.tokens += count as u64;
    }

    fn coldest(&self) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, &(key, _)) in self.gpu.iter().enumerate() {
            let f = self.freq[key as usize];
            if best.is_none_or(|(_, b)| f < b) {
                best = Some((i, f));
            }
        }
        best.map(|(i, _)| i)
    }
}

impl MoeScratch {
    fn new(store: ExpertStore) -> Self {
        let width = exp::EXPERT_WIDTH.max(exp::SHARED_EXPERT_WIDTH) as usize;
        Self {
            gate: vec![0.0; width],
            up: vec![0.0; width],
            intermediate: vec![0.0; width],
            expert: vec![0.0; WIDTH],
            resident_outputs: vec![0.0; (exp::EXPERT_USED + 1) * WIDTH],
            store,
            cpu: CpuExperts::new(),
            matrices: Vec::with_capacity(exp::EXPERT_USED),
            cpu_slots: Vec::with_capacity(exp::EXPERT_USED),
            cpu_experts: Vec::with_capacity(exp::EXPERT_USED),
            cpu_weights: Vec::with_capacity(exp::EXPERT_USED),
            requests: Vec::with_capacity(exp::EXPERT_USED + 1),
            predicted: Vec::with_capacity(exp::EXPERT_USED),
            prefetch: std::env::var("NOVA_PREFETCH").map_or(true, |v| v != "0"),
            overlap: std::env::var("NOVA_OVERLAP").map_or(true, |v| v != "0"),
            pipeline: std::env::var("NOVA_PIPELINE").map_or(true, |v| v != "0"),
            victim: std::env::var("NOVA_VRAM_VICTIM").is_ok_and(|v| v.parse::<u16>().is_ok_and(|n| n > 0)),
            victims: Vec::new(),
            held: Vec::new(),
            loading: Vec::with_capacity(exp::EXPERT_USED as usize),
            prefetch_top: std::env::var("NOVA_PREFETCH_TOP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4),
            ranked: Vec::with_capacity(exp::EXPERT_USED as usize),
            rank_stats: (std::env::var("NOVA_PREDICT_STATS").as_deref() == Ok("1"))
                .then_some([[0; 2]; exp::EXPERT_USED as usize]),
            trace: std::env::var_os("NOVA_EXPERT_TRACE")
                .and_then(|path| std::fs::File::create(path).ok())
                .map(|file| std::io::BufWriter::new(file)),
            precomputed: false,
            fused_router: Vec::new(),
            hot: HotPlacement::new(),
            retain: match std::env::var("NOVA_RAM_SHADOW_POLICY").map(|v| v.to_ascii_lowercase()).as_deref() {
                Ok("keep") | Ok("auto") => true,
                Ok("drop") => false,
                _ => r9_flag("NOVA_ADAPTIVE_CACHE"),
            },
            shadow_auto: std::env::var("NOVA_RAM_SHADOW_POLICY").is_ok_and(|v| v.eq_ignore_ascii_case("auto")),
            shadow_check: 0,
            shadow_ok: true,
            restore_per_token: std::env::var("NOVA_LEND_RESTORE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8),
            restore_left: 0,
            adaptive: r9_flag("NOVA_ADAPTIVE_PREFETCH").then(AdaptivePrefetch::new),
            ahead: std::env::var("NOVA_PREFETCH_AHEAD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(if r9_on() { 2 } else { 1 })
                .clamp(1, 2),
            ahead_logits: Vec::new(),
            ahead_valid: false,
            in_lanes: false,
            batch: BatchCounters::default(),
            lane_gpu: Vec::new(),
            lane_masks: Vec::new(),
            lane_uses: Vec::new(),
            commit_stats: std::env::var("NOVA_SPEC_COMMIT_STATS").map_or(true, |v| v != "0"),
        }
    }

    /// Round 10: whether a VRAM-resident expert keeps its RAM copy (shadow).
    fn keep_shadow(&mut self) -> bool {
        if !self.retain {
            return false;
        }
        if self.shadow_auto {
            if self.shadow_check % 64 == 0 {
                let floor = std::env::var("NOVA_SHADOW_FREE_MIB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(2048)
                    << 20;
                self.shadow_ok = experts::available_memory().is_none_or(|free| free > floor);
            }
            self.shadow_check = self.shadow_check.wrapping_add(1);
            return self.shadow_ok;
        }
        true
    }

    /// An expert's RAM copy is no longer needed for compute (it is in VRAM):
    /// free the slot, or keep it as a shadow (Round 9 adaptive cache).
    fn drop_ram(&mut self, block: u32, expert: usize) {
        if self.keep_shadow() {
            self.store.demote(block, expert);
        } else {
            self.store.release(block, expert);
        }
    }

    /// Round 9 VRAM lending: put this block's hot experts that a prompt took
    /// out of VRAM back, hottest first, from their RAM copies (shadows or
    /// complete reads). Ones not in RAM are read in the background first and
    /// uploaded on a later token. Bounded per token; only placement changes.
    fn restore_lent(&mut self, reader: &mut Reader<'_>, block: u32, experts: &Expert<'_>) -> io::Result<()> {
        if self.hot.on != Some(true) || self.hot.lent.is_empty() {
            return Ok(());
        }
        if block == 0 {
            self.restore_left = self.restore_per_token;
        }
        let base = block as usize * exp::EXPERT_COUNT as usize;
        let mut index = 0;
        let mut queued = false;
        let mut missing = Vec::new();
        while index < self.hot.lent.len() && self.restore_left > 0 {
            let (key, ranges) = self.hot.lent[index];
            let key_block = key as usize / exp::EXPERT_COUNT as usize;
            if key_block != block as usize {
                index += 1;
                continue;
            }
            let expert = key as usize - base;
            if reader.expert_resident(&ranges) {
                self.hot.lent.swap_remove(index);
                continue;
            }
            let Some((_slot, _generation, matrices)) = self.store.ready(block, expert) else {
                missing.push(expert);
                index += 1;
                continue;
            };
            // SAFETY: the slot is complete and page-locked; it is not handed
            // to another expert before `flush_victims` waits for this copy
            // (the next acquire or prefetch runs after it).
            let bytes = matrices.0.map(|m| unsafe { std::slice::from_raw_parts(m, MATRIX_BYTES) });
            match reader.victim_upload_async(&ranges, bytes)? {
                VictimUpload::Resident => self.held.push((block, expert)),
                VictimUpload::Queued => {
                    self.held.push((block, expert));
                    queued = true;
                }
                VictimUpload::Partial => {
                    queued = true;
                    index += 1;
                    continue;
                }
                VictimUpload::Rejected => break, // VRAM full again
            }
            let _ = experts;
            self.hot.lent.swap_remove(index);
            self.hot.gpu.push((key, ranges));
            self.hot.restored += 1;
            self.restore_left -= 1;
        }
        if !missing.is_empty() && self.restore_left > 0 {
            missing.truncate(self.restore_left);
            self.store.prefetch(block, &missing);
        }
        // Uploads still running are waited for by the next `flush_victims`,
        // which also frees (or shadows) the RAM copies of finished ones.
        let _ = queued;
        Ok(())
    }

    /// Round 8 hot placement switch, decided once the backend is known.
    fn ensure_hot(&mut self, reader: &mut Reader<'_>) {
        if self.hot.on.is_none() {
            let wanted = std::env::var("NOVA_GPU_HOT").map_or(true, |v| v != "0");
            let on = wanted && reader.set_hot_placement(true);
            if on {
                self.victim = false;
                self.store.disable_victims();
            }
            self.hot.on = Some(on);
        }
    }

    /// Round 9: this lane's router outputs: the ones `route_with_mixer` just
    /// computed, or the same projections as `apply` runs without them.
    fn lane_route(&mut self, reader: &mut Reader<'_>, block: u32, input: &[f32]) -> io::Result<LaneRoute> {
        let experts = exp::EXPERT_COUNT as usize;
        let predict = self.prefetch && block + 1 < exp::BLOCK_COUNT;
        let mut route = LaneRoute {
            logits: vec![0.0; experts],
            shared: 0.0,
            next: predict.then(|| vec![0.0; experts]),
        };
        self.ahead_valid = false;
        if std::mem::take(&mut self.precomputed) {
            let at = WIDTH + STREAMS;
            route.logits.copy_from_slice(&self.fused_router[at..at + experts]);
            route.shared = self.fused_router[at + experts];
            if let Some(next) = &mut route.next {
                next.copy_from_slice(&self.fused_router[at + experts + 1..at + 2 * experts + 1]);
            }
            return Ok(route);
        }
        let started = Instant::now();
        let mut shared = [0.0];
        if let Some(next) = &mut route.next {
            let router = [
                reader.layer(block, "ffn_gate_inp.weight")?,
                reader.layer(block, "ffn_gate_inp_shexp.weight")?,
                reader.layer(block + 1, "ffn_gate_inp.weight")?,
            ];
            reader.project_fused(&router, input, &mut [&mut route.logits, &mut shared, next])?;
        } else {
            let router = [
                reader.layer(block, "ffn_gate_inp.weight")?,
                reader.layer(block, "ffn_gate_inp_shexp.weight")?,
            ];
            reader.project_fused(&router, input, &mut [&mut route.logits, &mut shared])?;
        }
        route.shared = shared[0];
        profile::add(Phase::Router, started);
        Ok(route)
    }

    /// Round 9: the MoE block for all lanes of a verify pass. Same experts,
    /// kernels and summation order per lane as `apply`; what changes is that
    /// each distinct CPU expert is acquired (SSD/RAM) once for all lanes and
    /// its rows are applied to every lane that routed to it, and all
    /// VRAM-resident experts of all lanes run in one GPU launch.
    fn apply_lanes(
        &mut self,
        reader: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        inputs: &[f32],
        routes: &[LaneRoute],
        outputs: &mut [f32],
    ) -> io::Result<()> {
        let n = routes.len();
        self.flush_victims(reader)?;
        let started = Instant::now();
        let predict = self.prefetch && block + 1 < exp::BLOCK_COUNT;
        let mut selections = Vec::with_capacity(n);
        for route in routes {
            selections.push(route_topk(&route.logits, exp::EXPERT_USED, true)?);
        }
        profile::add(Phase::Router, started);
        self.ensure_hot(reader);
        if self.commit_stats {
            // Lane 0 is committed; draft lanes count once the pass is (see
            // `commit_lanes`). The placement clock and upload budget follow
            // the pass: one clock tick now, one per kept draft at commit, and
            // the upload budget of all its lanes.
            self.store.note_use(block, selections[0].iter().map(|pick| pick.expert));
            for (lane, selected) in selections.iter().enumerate().skip(1) {
                for pick in selected {
                    self.lane_uses.push((lane as u8, block, pick.expert as u16));
                }
            }
            if self.hot.on == Some(true) {
                if block == 0 {
                    self.hot.begin_token(reader);
                    self.hot.left = self.hot.left.saturating_mul(n);
                }
                for pick in &selections[0] {
                    self.hot.freq[block as usize * exp::EXPERT_COUNT as usize + pick.expert] += self.hot.inc;
                }
            }
        } else {
            for selected in &selections {
                self.store.note_use(block, selected.iter().map(|pick| pick.expert));
            }
            if self.hot.on == Some(true) {
                for selected in &selections {
                    if block == 0 {
                        self.hot.begin_token(reader);
                    }
                    for pick in selected {
                        self.hot.freq[block as usize * exp::EXPERT_COUNT as usize + pick.expert] += self.hot.inc;
                    }
                }
            }
        }
        self.ranked.clear();
        let experts = Expert {
            gate: reader.layer(block, "ffn_gate_exps.weight")?,
            up: reader.layer(block, "ffn_up_exps.weight")?,
            down: reader.layer(block, "ffn_down_exps.weight")?,
        };
        let shared = Expert {
            gate: reader.layer(block, "ffn_gate_shexp.weight")?,
            up: reader.layer(block, "ffn_up_shexp.weight")?,
            down: reader.layer(block, "ffn_down_shexp.weight")?,
        };
        let model = reader.model();
        let shared_ranges = shared.ranges(model, 0)?;
        let mut requests: Vec<Vec<[FileRange; 3]>> = Vec::with_capacity(n);
        for selected in &selections {
            let mut list = Vec::with_capacity(selected.len() + 1);
            for pick in selected {
                list.push(experts.ranges(model, pick.expert)?);
            }
            list.push(shared_ranges);
            requests.push(list);
        }
        let mut masks = std::mem::take(&mut self.lane_masks);
        reader.launch_experts_lanes(&requests, exp::EXPERT_WIDTH as usize, inputs, &mut masks)?;
        // Union of the lanes' CPU experts (first-use order) and per-lane lists.
        self.cpu_experts.clear();
        let mut lane_lists: Vec<experts::LaneExperts> = Vec::with_capacity(n);
        for (lane, selected) in selections.iter().enumerate() {
            let mut list = Vec::with_capacity(selected.len());
            for (slot, pick) in selected.iter().enumerate() {
                if masks[lane] & (1 << slot) == 0 {
                    let index = match self.cpu_experts.iter().position(|&e| e == pick.expert) {
                        Some(index) => index,
                        None => {
                            self.cpu_experts.push(pick.expert);
                            self.cpu_experts.len() - 1
                        }
                    };
                    list.push((index, pick.weight));
                }
            }
            self.batch.cpu_lane_experts += list.len() as u64;
            lane_lists.push(list);
        }
        self.batch.cpu_union_experts += self.cpu_experts.len() as u64;
        let cpu = (|| {
            let started = Instant::now();
            if self.overlap {
                self.store.acquire_overlapped(block, &self.cpu_experts, &mut self.matrices, &mut self.loading);
            } else {
                self.loading.clear();
                self.store.acquire(pool, block, &self.cpu_experts, &mut self.matrices)?;
            }
            profile::add(Phase::ExpertIo, started);
            if predict {
                let next = Expert {
                    gate: reader.layer(block + 1, "ffn_gate_exps.weight")?,
                    up: reader.layer(block + 1, "ffn_up_exps.weight")?,
                    down: reader.layer(block + 1, "ffn_down_exps.weight")?,
                };
                self.predicted.clear();
                // Round 10: later lanes are speculative (often rejected), so
                // they prefetch only their most confident picks; lane 0 is
                // always committed and keeps the full depth (less SSD read
                // amplification from drafts that will not be accepted).
                for (lane, route) in routes.iter().enumerate() {
                    let Some(next_logits) = &route.next else { continue };
                    let depth = if lane == 0 { self.prefetch_top } else { (self.prefetch_top / 2).max(1) };
                    for (rank, pick) in route_topk(next_logits, exp::EXPERT_USED, true)?.into_iter().enumerate() {
                        if rank < depth
                            && !self.predicted.contains(&pick.expert)
                            && !reader.expert_resident(&next.ranges(model, pick.expert)?)
                        {
                            self.predicted.push(pick.expert);
                        }
                    }
                }
                self.store.prefetch(block + 1, &self.predicted);
            }
            let started = Instant::now();
            let (store, loading, union) = (&mut self.store, &self.loading, &self.cpu_experts);
            let late: Vec<usize> = loading.iter().map(|&(index, _)| index).collect();
            let result = self.cpu.compute_lanes(pool, &self.matrices, &lane_lists, inputs, outputs, &late, |index| {
                let slot = loading.iter().find(|&&(i, _)| i == index).map_or(0, |&(_, slot)| slot);
                store.poll_loaded(block, union[index], slot)
            });
            let waited = match result {
                Ok(nanos) => nanos,
                Err(error) => {
                    self.store.abandon_loading(&self.loading);
                    return Err(error);
                }
            };
            profile::add_nanos(Phase::ExpertWait, waited);
            let total = started.elapsed().as_nanos() as u64;
            profile::add_nanos(Phase::ExpertCpu, total.saturating_sub(waited));
            Ok::<_, io::Error>(())
        })();
        let started = Instant::now();
        let launched: usize = masks.iter().map(|mask| mask.count_ones() as usize).sum();
        self.lane_gpu.resize(launched.max(1) * WIDTH, 0.0);
        let waited = reader.wait_experts(&mut self.lane_gpu);
        profile::add(Phase::ExpertGpuWait, started);
        cpu?;
        waited?;

        let mut at = 0;
        for (lane, selected) in selections.iter().enumerate() {
            let output = &mut outputs[lane * WIDTH..(lane + 1) * WIDTH];
            for (slot, pick) in selected.iter().enumerate() {
                if masks[lane] & (1 << slot) != 0 {
                    accumulate_expert(output, &self.lane_gpu[at * WIDTH..][..WIDTH], pick.weight);
                    at += 1;
                }
            }
            let started = Instant::now();
            let shared_weight = sigmoid(routes[lane].shared);
            if masks[lane] & (1 << selected.len()) != 0 {
                accumulate_expert(output, &self.lane_gpu[at * WIDTH..][..WIDTH], shared_weight);
                at += 1;
            } else {
                let input = &inputs[lane * WIDTH..(lane + 1) * WIDTH];
                self.project_expert(reader, &shared, 0, exp::SHARED_EXPERT_WIDTH as usize, input)?;
                accumulate_expert(output, &self.expert, shared_weight);
            }
            profile::add(Phase::Shared, started);
        }
        self.lane_masks = masks;

        let started = Instant::now();
        if self.hot.on == Some(true) {
            self.place_hot(reader, block, &experts)?;
        } else if !self.victim {
            for (&expert, matrices) in self.cpu_experts.iter().zip(&self.matrices) {
                // SAFETY: the store is not mutated until the next acquire.
                let bytes = matrices.0.map(|m| unsafe { std::slice::from_raw_parts(m, MATRIX_BYTES) });
                reader.promote_expert(&experts.ranges(model, expert)?, bytes)?;
            }
        }
        for index in 0..self.cpu_experts.len() {
            let expert = self.cpu_experts[index];
            if reader.expert_resident(&experts.ranges(model, expert)?) {
                self.drop_ram(block, expert);
            }
        }
        self.restore_lent(reader, block, &experts)?;
        profile::add(Phase::Promote, started);
        Ok(())
    }

    /// Run the FFN mixer and this block's router projections in one GPU
    /// round trip. On success writes `hidden` and returns the residual
    /// injection; `apply` then reuses the stored router outputs.
    fn route_with_mixer(
        &mut self,
        reader: &mut Reader<'_>,
        block: u32,
        streams: &[f32],
        hidden: &mut [f32],
    ) -> io::Result<Option<[f32; STREAMS]>> {
        self.precomputed = false;
        if std::env::var_os("NOVA_NO_FUSED_MIXER").is_some() {
            return Ok(None);
        }
        let mixer = Mixer::for_block(reader, block, "ffn")?;
        let predict = self.prefetch && block + 1 < exp::BLOCK_COUNT;
        // Round 9: the router of block + 2 on the same input, for prefetching
        // two layers ahead (decode only; a verify pass uses one layer).
        let ahead = predict && self.ahead >= 2 && block + 2 < exp::BLOCK_COUNT && !self.in_lanes;
        let mut tensors = vec![
            reader.layer(block, "ffn_gate_inp.weight")?,
            reader.layer(block, "ffn_gate_inp_shexp.weight")?,
        ];
        if predict {
            tensors.push(reader.layer(block + 1, "ffn_gate_inp.weight")?);
        }
        if ahead {
            tensors.push(reader.layer(block + 2, "ffn_gate_inp.weight")?);
        }
        let experts = exp::EXPERT_COUNT as usize;
        let len = WIDTH + STREAMS + experts + 1 + if predict { experts } else { 0 } + if ahead { experts } else { 0 };
        self.ahead_valid = false;
        self.fused_router.resize(len, 0.0);
        if !reader.mixer_many_gpu(
            mixer.norm,
            mixer.down,
            mixer.up,
            RANK + STREAMS,
            EPS,
            &tensors,
            streams,
            &mut self.fused_router,
        )? {
            return Ok(None);
        }
        hidden.copy_from_slice(&self.fused_router[..WIDTH]);
        let mut inject = [0.0; STREAMS];
        inject.copy_from_slice(&self.fused_router[WIDTH..WIDTH + STREAMS]);
        self.precomputed = true;
        if ahead {
            let at = WIDTH + STREAMS + 2 * experts + 1;
            self.ahead_logits.clear();
            self.ahead_logits.extend_from_slice(&self.fused_router[at..at + experts]);
            self.ahead_valid = true;
        }
        Ok(Some(inject))
    }

    /// Finish queued victim uploads, then release their RAM slots in order.
    fn flush_victims(&mut self, reader: &mut Reader<'_>) -> io::Result<()> {
        let started = Instant::now();
        let finished = reader.finish_uploads();
        profile::add(Phase::UploadWait, started);
        for (block, expert) in std::mem::take(&mut self.held) {
            self.drop_ram(block, expert);
        }
        finished
    }

    fn apply(
        &mut self,
        reader: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        self.flush_victims(reader)?;
        let started = Instant::now();
        let mut logits = [0.0; exp::EXPERT_COUNT as usize];
        let mut shared_gate = [0.0];
        // The next block's router on this input predicts its experts well
        // enough to start reading them from the SSD one block early.
        let mut next_logits = [0.0; exp::EXPERT_COUNT as usize];
        let predict = self.prefetch && block + 1 < exp::BLOCK_COUNT;
        if std::mem::take(&mut self.precomputed) {
            let experts = exp::EXPERT_COUNT as usize;
            let at = WIDTH + STREAMS;
            logits.copy_from_slice(&self.fused_router[at..at + experts]);
            shared_gate[0] = self.fused_router[at + experts];
            if predict {
                next_logits.copy_from_slice(&self.fused_router[at + experts + 1..at + 2 * experts + 1]);
            }
        } else if predict {
            let router = [
                reader.layer(block, "ffn_gate_inp.weight")?,
                reader.layer(block, "ffn_gate_inp_shexp.weight")?,
                reader.layer(block + 1, "ffn_gate_inp.weight")?,
            ];
            reader.project_fused(
                &router,
                input,
                &mut [&mut logits, &mut shared_gate, &mut next_logits],
            )?;
        } else {
            let router = [
                reader.layer(block, "ffn_gate_inp.weight")?,
                reader.layer(block, "ffn_gate_inp_shexp.weight")?,
            ];
            reader.project_fused(&router, input, &mut [&mut logits, &mut shared_gate])?;
        }
        let selected = route_topk(&logits, exp::EXPERT_USED, true)?;
        profile::add(Phase::Router, started);
        self.store.note_use(block, selected.iter().map(|pick| pick.expert));
        if let Some(adaptive) = &mut self.adaptive {
            let chosen: Vec<usize> = selected.iter().map(|pick| pick.expert).collect();
            adaptive.score(block, &chosen);
        }
        if self.hot.on.is_none() {
            let wanted = std::env::var("NOVA_GPU_HOT").map_or(true, |v| v != "0");
            let on = wanted && reader.set_hot_placement(true);
            if on {
                self.victim = false;
                self.store.disable_victims();
            }
            self.hot.on = Some(on);
        }
        if self.hot.on == Some(true) {
            if block == 0 {
                self.hot.begin_token(reader);
            }
            for pick in &selected {
                self.hot.freq[block as usize * exp::EXPERT_COUNT as usize + pick.expert] += self.hot.inc;
            }
        }
        if let Some(trace) = &mut self.trace {
            use std::io::Write;
            for pick in &selected {
                trace.write_all(&(block as u16).to_le_bytes())?;
                trace.write_all(&(pick.expert as u16).to_le_bytes())?;
            }
        }
        if let Some(stats) = &mut self.rank_stats {
            if block > 0 {
                for (rank, &expert) in self.ranked.iter().enumerate() {
                    stats[rank][0] += 1;
                    stats[rank][1] += u64::from(selected.iter().any(|pick| pick.expert == expert));
                }
            }
            self.ranked.clear();
        }

        let experts = Expert {
            gate: reader.layer(block, "ffn_gate_exps.weight")?,
            up: reader.layer(block, "ffn_up_exps.weight")?,
            down: reader.layer(block, "ffn_down_exps.weight")?,
        };
        let shared = Expert {
            gate: reader.layer(block, "ffn_gate_shexp.weight")?,
            up: reader.layer(block, "ffn_up_shexp.weight")?,
            down: reader.layer(block, "ffn_down_shexp.weight")?,
        };
        let model = reader.model();
        self.requests.clear();
        for pick in &selected {
            self.requests.push(experts.ranges(model, pick.expert)?);
        }
        self.requests.push(shared.ranges(model, 0)?);
        let shared_slot = selected.len();

        // Resident experts and the shared expert run on the GPU while the
        // CPU reads and evaluates the others.
        let mask = reader.launch_experts(&self.requests, exp::EXPERT_WIDTH as usize, input)?;
        self.cpu_slots.clear();
        self.cpu_experts.clear();
        self.cpu_weights.clear();
        for (slot, pick) in selected.iter().enumerate() {
            if mask & (1 << slot) == 0 {
                self.cpu_slots.push(slot);
                self.cpu_experts.push(pick.expert);
                self.cpu_weights.push(pick.weight);
            }
        }
        let cpu = (|| {
            let started = Instant::now();
            if self.overlap {
                self.store.acquire_overlapped(block, &self.cpu_experts, &mut self.matrices, &mut self.loading);
            } else {
                self.loading.clear();
                self.store
                    .acquire(pool, block, &self.cpu_experts, &mut self.matrices)?;
            }
            profile::add(Phase::ExpertIo, started);
            if predict {
                let next = Expert {
                    gate: reader.layer(block + 1, "ffn_gate_exps.weight")?,
                    up: reader.layer(block + 1, "ffn_up_exps.weight")?,
                    down: reader.layer(block + 1, "ffn_down_exps.weight")?,
                };
                self.predicted.clear();
                // Round 9 adaptive depth: the ranks whose predictions tend to
                // be used (at least 2, so a cold start still prefetches).
                let top = match &self.adaptive {
                    Some(adaptive) => adaptive.depth(false).clamp(2, exp::EXPERT_USED as usize),
                    None => self.prefetch_top,
                };
                let ranked = route_topk(&next_logits, exp::EXPERT_USED, true)?;
                for (rank, pick) in ranked.iter().enumerate() {
                    if self.rank_stats.is_some() {
                        self.ranked.push(pick.expert);
                    }
                    if rank < top && !reader.expert_resident(&next.ranges(model, pick.expert)?) {
                        self.predicted.push(pick.expert);
                    }
                }
                if let Some(adaptive) = &mut self.adaptive {
                    adaptive.pending.push((block + 1, ranked.iter().map(|pick| pick.expert).collect(), false));
                }
                self.store.prefetch(block + 1, &self.predicted);
                // Round 9 two-layer-ahead: fewer, confident ranks, queued
                // after the next layer's reads (demand and next-layer first).
                if std::mem::take(&mut self.ahead_valid) && block + 2 < exp::BLOCK_COUNT {
                    let far = Expert {
                        gate: reader.layer(block + 2, "ffn_gate_exps.weight")?,
                        up: reader.layer(block + 2, "ffn_up_exps.weight")?,
                        down: reader.layer(block + 2, "ffn_down_exps.weight")?,
                    };
                    let depth = match &self.adaptive {
                        Some(adaptive) => adaptive.depth(true).min(4),
                        None => 2,
                    };
                    let ranked = route_topk(&self.ahead_logits, exp::EXPERT_USED, true)?;
                    let mut far_list = Vec::with_capacity(depth);
                    for pick in ranked.iter().take(depth) {
                        if !reader.expert_resident(&far.ranges(model, pick.expert)?) {
                            far_list.push(pick.expert);
                        }
                    }
                    if let Some(adaptive) = &mut self.adaptive {
                        adaptive.pending.push((block + 2, ranked.iter().map(|pick| pick.expert).collect(), true));
                    }
                    self.store.prefetch(block + 2, &far_list);
                }
            }
            let started = Instant::now();
            // Blocking SSD waits are timed as ExpertWait and excluded from
            // ExpertCpu, so the two phases never double-count.
            let mut waited = 0u64;
            if self.loading.is_empty() {
                self.cpu
                    .compute(pool, &self.matrices, &self.cpu_weights, input, output);
            } else if self.pipeline {
                let (store, loading, experts) = (&mut self.store, &self.loading, &self.cpu_experts);
                let late: Vec<usize> = loading.iter().map(|&(index, _)| index).collect();
                let result = self.cpu.compute_pipelined(pool, &self.matrices, &self.cpu_weights, input, output, &late,
                    |index| {
                        let slot = loading.iter().find(|&&(i, _)| i == index).map_or(0, |&(_, slot)| slot);
                        store.poll_loaded(block, experts[index], slot)
                    });
                match result {
                    Ok(nanos) => waited = nanos,
                    Err(error) => {
                        self.store.abandon_loading(&self.loading);
                        return Err(error);
                    }
                }
                profile::add_nanos(Phase::ExpertWait, waited);
            } else {
                let late: Vec<usize> = self.loading.iter().map(|&(index, _)| index).collect();
                let (store, loading, experts) = (&mut self.store, &self.loading, &self.cpu_experts);
                let wait_started = std::cell::Cell::new(None);
                let wait_nanos = std::cell::Cell::new(0u64);
                self.cpu.compute_overlapped(pool, &self.matrices, &self.cpu_weights, input, output, &late,
                    || {
                        wait_started.set(Some(Instant::now()));
                        let result = store.wait_loaded(block, experts, loading);
                        wait_nanos.set(wait_started.get().map_or(0, |t| t.elapsed().as_nanos() as u64));
                        result
                    })?;
                waited = wait_nanos.get();
            }
            let total = started.elapsed().as_nanos() as u64;
            profile::add_nanos(Phase::ExpertCpu, total.saturating_sub(waited));
            Ok::<_, io::Error>(())
        })();
        let started = Instant::now();
        let waited = reader.wait_experts(&mut self.resident_outputs);
        profile::add(Phase::ExpertGpuWait, started);
        cpu?;
        waited?;

        let mut at = 0;
        for (slot, pick) in selected.iter().enumerate() {
            if mask & (1 << slot) != 0 {
                accumulate_expert(output, &self.resident_outputs[at * WIDTH..][..WIDTH], pick.weight);
                at += 1;
            }
        }
        let started = Instant::now();
        let shared_weight = sigmoid(shared_gate[0]);
        if mask & (1 << shared_slot) != 0 {
            accumulate_expert(output, &self.resident_outputs[at * WIDTH..][..WIDTH], shared_weight);
        } else {
            self.project_expert(reader, &shared, 0, exp::SHARED_EXPERT_WIDTH as usize, input)?;
            accumulate_expert(output, &self.expert, shared_weight);
        }
        profile::add(Phase::Shared, started);

        let started = Instant::now();
        if self.hot.on == Some(true) {
            self.place_hot(reader, block, &experts)?;
        } else if self.victim {
            // RAM evictions that earned VRAM: upload, then free the RAM slot.
            let mut queued = false;
            let mut victims = std::mem::take(&mut self.victims);
            self.store.take_victims(&mut victims);
            let model = reader.model();
            for &(vblock, expert, matrices) in &victims {
                let tensors = Expert {
                    gate: reader.layer(vblock, "ffn_gate_exps.weight")?,
                    up: reader.layer(vblock, "ffn_up_exps.weight")?,
                    down: reader.layer(vblock, "ffn_down_exps.weight")?,
                };
                let ranges = tensors.ranges(model, expert)?;
                // SAFETY: the slot is held (not reused) until released below.
                let bytes = matrices.0.map(|m| unsafe { std::slice::from_raw_parts(m, MATRIX_BYTES) });
                match reader.victim_upload_async(&ranges, bytes)? {
                    VictimUpload::Resident => self.held.push((vblock, expert)),
                    VictimUpload::Queued => {
                        self.held.push((vblock, expert));
                        queued = true;
                    }
                    VictimUpload::Partial => queued = true,
                    VictimUpload::Rejected => {}
                }
            }
            self.victims = victims;
            // Nothing left running: release now, as the synchronous path did.
            if !queued {
                self.flush_victims(reader)?;
            }
        } else {
            for (&slot, matrices) in self.cpu_slots.iter().zip(&self.matrices) {
                // SAFETY: the store is not mutated until the next acquire.
                let bytes = matrices.0.map(|m| unsafe { std::slice::from_raw_parts(m, MATRIX_BYTES) });
                reader.promote_expert(&self.requests[slot], bytes)?;
            }
        }
        // Keep RAM and VRAM exclusive so together they hold more experts.
        for index in 0..self.cpu_slots.len() {
            let (slot, expert) = (self.cpu_slots[index], self.cpu_experts[index]);
            if reader.expert_resident(&self.requests[slot]) {
                self.drop_ram(block, expert);
            }
        }
        self.restore_lent(reader, block, &experts)?;
        profile::add(Phase::Promote, started);
        Ok(())
    }

    /// Hot placement after a layer: offer this layer's CPU experts, hottest
    /// first, to VRAM. The RAM slot of an uploaded expert is held until its
    /// copy finished (`flush_victims`), then released (RAM and VRAM stay
    /// exclusive).
    /// Round 10.3: the last verify pass kept its first `keep` lanes: their
    /// draft-lane expert picks become uses, the rejected ones are dropped.
    fn commit_lanes(&mut self, keep: usize) {
        if self.lane_uses.is_empty() {
            return;
        }
        let hot = self.hot.on == Some(true);
        let kept_lanes = self.lane_uses.iter().filter(|u| (u.0 as usize) < keep).map(|u| u.0).max().unwrap_or(0);
        if hot && kept_lanes > 0 {
            self.hot.advance(kept_lanes as usize);
        }
        let uses = std::mem::take(&mut self.lane_uses);
        for &(lane, block, expert) in &uses {
            if (lane as usize) < keep {
                self.store.note_use(block, std::iter::once(expert as usize));
                if hot {
                    self.hot.freq[block as usize * exp::EXPERT_COUNT as usize + expert as usize] += self.hot.inc;
                }
            } else {
                self.batch.dropped_lane_uses += 1;
            }
        }
        self.lane_uses = uses;
        self.lane_uses.clear();
    }

    fn place_hot(&mut self, reader: &mut Reader<'_>, block: u32, experts: &Expert<'_>) -> io::Result<()> {
        if self.hot.left == 0 || self.cpu_experts.is_empty() {
            return Ok(());
        }
        let model = reader.model();
        let base = block as usize * exp::EXPERT_COUNT as usize;
        let mut order: Vec<usize> = (0..self.cpu_experts.len()).collect();
        order.sort_by(|&a, &b| {
            self.hot.freq[base + self.cpu_experts[b]].total_cmp(&self.hot.freq[base + self.cpu_experts[a]])
        });
        let mut queued = false;
        for index in order {
            if self.hot.left == 0 {
                break;
            }
            let expert = self.cpu_experts[index];
            let key = (base + expert) as u32;
            let f = self.hot.freq[key as usize];
            let ranges = experts.ranges(model, expert)?;
            if self.hot.full {
                let Some(cold) = self.hot.coldest() else { break };
                let (cold_key, cold_ranges) = self.hot.gpu[cold];
                if f <= self.hot.hyst * self.hot.freq[cold_key as usize] {
                    break; // candidates are sorted: none of the rest is hotter
                }
                if !reader.evict_expert(&cold_ranges) {
                    self.hot.gpu.swap_remove(cold);
                    continue;
                }
                self.hot.gpu.swap_remove(cold);
                self.hot.evictions += 1;
            }
            let matrices = self.matrices[index];
            // SAFETY: the slot stays held (not reused) until `flush_victims`.
            let bytes = matrices.0.map(|m| unsafe { std::slice::from_raw_parts(m, MATRIX_BYTES) });
            match reader.victim_upload_async(&ranges, bytes)? {
                VictimUpload::Resident => {
                    self.held.push((block, expert));
                }
                VictimUpload::Queued => {
                    self.held.push((block, expert));
                    queued = true;
                }
                VictimUpload::Partial => {
                    queued = true;
                    continue;
                }
                VictimUpload::Rejected => {
                    if self.hot.full {
                        break;
                    }
                    // VRAM is full: from now on replace the coldest expert.
                    self.hot.full = true;
                    self.hot.left = self.hot.left.min(self.hot.per_token);
                    continue;
                }
            }
            self.hot.gpu.push((key, ranges));
            self.hot.uploads += 1;
            self.hot.left -= 1;
        }
        if !queued {
            self.flush_victims(reader)?;
        }
        Ok(())
    }

    fn project_expert(
        &mut self,
        reader: &mut Reader<'_>,
        weights: &Expert<'_>,
        index: usize,
        width: usize,
        input: &[f32],
    ) -> io::Result<()> {
        let gate = &mut self.gate[..width];
        let up = &mut self.up[..width];
        let intermediate = &mut self.intermediate[..width];
        reader.project(weights.gate, index * width, input, gate)?;
        reader.project(weights.up, index * width, input, up)?;
        swiglu(gate, up, intermediate)?;
        reader.project(weights.down, index * WIDTH, intermediate, &mut self.expert)
    }
}

struct Expert<'a> {
    gate: &'a Tensor,
    up: &'a Tensor,
    down: &'a Tensor,
}

impl Expert<'_> {
    /// File ranges of one expert's gate, up and down matrices.
    fn ranges(&self, model: &ModelFile, index: usize) -> io::Result<[FileRange; 3]> {
        let at = (index * MATRIX_BYTES) as u64;
        Ok([
            model.tensor_range(self.gate, at, MATRIX_BYTES)?,
            model.tensor_range(self.up, at, MATRIX_BYTES)?,
            model.tensor_range(self.down, at, MATRIX_BYTES)?,
        ])
    }
}

fn accumulate_expert(output: &mut [f32], expert: &[f32], weight: f32) {
    for (dst, &x) in output.iter_mut().zip(expert) {
        *dst += x * weight;
    }
}

fn bad_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

struct CausalConv {
    history: Vec<f32>,
    cursor: usize,
    channels: usize,
    dilation: usize,
}

impl CausalConv {
    fn new(channels: usize, dilation: usize) -> Self {
        Self {
            history: vec![0.0; channels * (TAPS - 1) * dilation],
            cursor: 0,
            channels,
            dilation,
        }
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
        self.cursor = 0;
    }

    fn save(&self, out: &mut dyn io::Write) -> io::Result<()> {
        snapshot::put_f32s(out, &self.history)?;
        snapshot::put_u64(out, self.cursor as u64)
    }

    fn load(&mut self, input: &mut dyn io::Read) -> io::Result<()> {
        let history = snapshot::get_f32s(input)?;
        if history.len() != self.history.len() {
            return Err(snapshot::bad("convolution shape"));
        }
        self.history = history;
        self.cursor = snapshot::get_u64(input)? as usize;
        Ok(())
    }

    /// Round 9: (cursor, row at cursor) before the next `apply`.
    fn checkpoint(&self) -> (usize, Vec<f32>) {
        let start = self.cursor * self.channels;
        (self.cursor, self.history[start..start + self.channels].to_vec())
    }

    /// Round 9: undo one `apply` recorded by `checkpoint`.
    fn undo(&mut self, saved: &(usize, Vec<f32>)) {
        let (cursor, row) = saved;
        let start = cursor * self.channels;
        self.history[start..start + self.channels].copy_from_slice(row);
        self.cursor = *cursor;
    }

    fn apply(&mut self, input: &[f32], kernel: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.channels);
        debug_assert_eq!(output.len(), self.channels);
        debug_assert_eq!(kernel.len(), self.channels * TAPS);
        let period = (TAPS - 1) * self.dilation;
        let starts: [usize; TAPS - 1] = std::array::from_fn(|tap| {
            ((self.cursor + tap * self.dilation) % period) * self.channels
        });
        for (channel, (weights, dst)) in kernel.chunks_exact(TAPS).zip(output).enumerate() {
            let mut value = 0.0;
            for (&start, &weight) in starts.iter().zip(weights) {
                value += self.history[start + channel] * weight;
            }
            *dst = value + input[channel] * weights[TAPS - 1];
        }
        let start = self.cursor * self.channels;
        self.history[start..start + self.channels].copy_from_slice(input);
        self.cursor = (self.cursor + 1) % period;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_checkpoint() -> Checkpoint {
        let state = attention::State::new();
        Checkpoint {
            position: 4321,
            previous: [7; exp::PLE_NGRAM - 1],
            rope_next: 4400,
            attention: vec![(3, state.mark()), (7, state.mark())],
            delta: vec![(0, vec![1, 2, 3]), (1, Vec::new()), (2, vec![9; 1000])],
            ple: vec![5, 6],
            bytes: 1005,
        }
    }

    #[test]
    fn checkpoint_record_round_trips() {
        let cp = sample_checkpoint();
        let mut bytes = Vec::new();
        cp.write_to(&mut bytes).unwrap();
        let back = Checkpoint::read_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(back.position, cp.position);
        assert_eq!(back.previous, cp.previous);
        assert_eq!(back.rope_next, cp.rope_next);
        assert_eq!(back.delta, cp.delta);
        assert_eq!(back.ple, cp.ple);
        assert_eq!(back.bytes, cp.bytes);
        assert_eq!(back.attention.iter().map(|(b, _)| *b).collect::<Vec<_>>(), vec![3, 7]);
        // A second record follows the first exactly (records are self-delimiting).
        let mut two = bytes.clone();
        two.extend_from_slice(&bytes);
        let mut input = two.as_slice();
        Checkpoint::read_from(&mut input).unwrap();
        Checkpoint::read_from(&mut input).unwrap();
        assert!(input.is_empty());
    }

    #[test]
    fn checkpoint_record_rejects_damage() {
        let mut bytes = Vec::new();
        sample_checkpoint().write_to(&mut bytes).unwrap();
        let mut bad_tag = bytes.clone();
        bad_tag[0] ^= 1;
        assert!(Checkpoint::read_from(&mut bad_tag.as_slice()).is_err());
        let cut = &bytes[..bytes.len() - 1];
        assert!(Checkpoint::read_from(&mut &cut[..]).is_err());
    }

    #[test]
    fn dilated_conv_uses_oldest_to_newest_taps_after_wrap() {
        let mut conv = CausalConv::new(1, 2);
        let weights = [1000.0, 100.0, 10.0, 1.0];
        let mut out = [0.0];
        for position in 0..10 {
            let input = position as f32 + 1.0;
            conv.apply(&[input], &weights, &mut out);
            let expected: f32 = weights
                .into_iter()
                .enumerate()
                .filter_map(|(tap, weight)| {
                    (position as usize)
                        .checked_sub(2 * (TAPS - 1 - tap))
                        .map(|index| (index as f32 + 1.0) * weight)
                })
                .sum();
            assert_eq!(out[0], expected);
        }
        conv.reset();
        conv.apply(&[3.0], &weights, &mut out);
        assert_eq!(out, [3.0]);
    }
}

impl Drop for MoeScratch {
    fn drop(&mut self) {
        if let Some(stats) = &self.rank_stats {
            let line: Vec<String> = stats
                .iter()
                .enumerate()
                .map(|(rank, [n, hit])| format!("r{}={:.0}%", rank + 1, *hit as f64 * 100.0 / (*n).max(1) as f64))
                .collect();
            eprintln!("next-block prediction accuracy by rank: {}", line.join(" "));
        }
    }
}

fn hot_experts_path() -> Option<std::path::PathBuf> {
    std::env::var_os("NOVA_HOT_EXPERTS").map(std::path::PathBuf::from)
}

/// r10.5: log text of a fallback rung.
fn rung_text(rung: prefill::Rung) -> String {
    match rung {
        prefill::Rung::Relieve => "retry the same tile after freeing VRAM".into(),
        prefill::Rung::Smaller(tokens) => format!("retry with a {tokens}-token tile"),
        prefill::Rung::Floor => "retry the minimum tile with the VRAM reserve at its floor".into(),
        prefill::Rung::Cpu => "finish the prompt on the CPU prompt path".into(),
        prefill::Rung::Fail => "give up (request fails, engine stays up)".into(),
    }
}
