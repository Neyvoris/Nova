//! Layer-major prompt tiles with CPU routed experts grouped by their weight matrix.

use super::{
    super::{
        accumulate_expert, add_residual, check_finite, exp, experts::Matrices, silu, Expert,
        attention::TileScratch, Forward, LayerState, Mixer, EPS,
    },
    Scratch, BATCH, GROUPED_BATCH, STREAMS, WIDE, WIDTH,
};
use crate::{
    ops::{route_topk, sigmoid, Pick},
    pool::{Pool, SyncPtr},
    profile::{self, Phase},
    q8,
};
use std::{io, ops::Range, time::Instant};

const PICKS: usize = exp::EXPERT_USED;
const MIDDLE: usize = exp::EXPERT_WIDTH as usize;
const GATE_ROWS: usize = 32;
const DOWN_ROWS: usize = 64;

pub(in super::super) struct ExpertTile {
    streams: Vec<Vec<f32>>,
    inputs: Vec<Vec<f32>>,
    injections: [[f32; STREAMS]; GROUPED_BATCH],
    selected: Vec<Vec<Pick>>,
    shared_weights: [f32; GROUPED_BATCH],
    plan: Plan,
    work: Work,
    experts: Vec<usize>,
    matrices: Vec<Matrices>,
    routed: u64,
    acquired: u64,
    /// GPU tiles: the tile's streams packed contiguously, and mixer outputs.
    packed: Vec<f32>,
    /// Routed-expert and router inputs of the tile (tokens x 2048).
    moe_input: Vec<f32>,
    /// `tile_hidden` holds this block's FFN inputs (set by `gpu_inputs`).
    hidden_in_tile: bool,
    tile_hidden: Vec<f32>,
    tile_inject: Vec<f32>,
    /// Router and shared expert run on the GPU for the tile.
    gpu_ffn: bool,
    tile_logits: Vec<f32>,
    tile_gate: Vec<f32>,
    tile_shared: Vec<f32>,
    /// Attention layers as GPU tiles (NOVA_GPU_ATTENTION_TILE=0 disables).
    attention_tiles: bool,
    attention: TileScratch,
    tile_branch: Vec<f32>,
    /// Routed experts on the GPU (NOVA_GPU_EXPERTS=0 disables).
    gpu_experts: bool,
    tile_groups: Vec<([*const u8; 3], u32, u32)>,
    tile_lanes: Vec<u32>,
    tile_out: Vec<f32>,
    /// Weighted top-k sum on the GPU (NOVA_GPU_MIX=0 disables): the GPU
    /// returns one row per token instead of one per use.
    gpu_mix: bool,
    mix_weights: Vec<f32>,
    mix_slots: Vec<u32>,
    mixed: bool,
    /// Streams stay on the GPU for the whole tile (NOVA_RESIDENT=0 disables);
    /// `host_fresh` marks that `self.streams` must be uploaded again.
    resident_enabled: bool,
    resident: bool,
    host_fresh: bool,
    flat_inject: Vec<f32>,
    /// Prefetch the next layer's experts during GPU expert tiles
    /// (NOVA_PREFILL_PREFETCH=0 disables).
    prefetch_next: bool,
    prefetch_depth: u32,
    all_experts: Vec<usize>,
    /// Upload the next layer's RAM-ready experts into a VRAM stage while
    /// its mixer runs (off by default, NOVA_GPU_STAGE=1 enables; NOVA_STAGE_EXPERTS sizes it).
    stage_enabled: bool,
    stage_capacity: usize,
    stage_block: Option<u32>,
    /// Per expert: (stage index, RAM slot, slot generation) or index u32::MAX.
    stage_ids: Vec<(u32, u32, u32)>,
    stage_matrices: Vec<[*const u8; 3]>,
    tile_staged: Vec<u32>,
    ple_rows: Vec<f32>,
    /// r10.5 VRAM fallback: run the tile on the CPU paths (set by
    /// `Forward::advance_prompt` for the last rung only).
    pub(in super::super) force_cpu: bool,
}

/// r10.5 test hook (no effect unless set): NOVA_TEST_TILE_OOM_ABOVE=N makes
/// every GPU prompt tile of more than N tokens report "out of VRAM" at block
/// NOVA_TEST_TILE_OOM_BLOCK (default 36) before it touches that block, the
/// way the 2026-12-18 refusal did. Exercises the rewind and tile ladder
/// without another program filling VRAM.
fn test_tile_oom(block: u32, lanes: usize) -> bool {
    static HOOK: std::sync::OnceLock<Option<(usize, u32)>> = std::sync::OnceLock::new();
    let hook = HOOK.get_or_init(|| {
        let above = std::env::var("NOVA_TEST_TILE_OOM_ABOVE").ok()?.parse::<usize>().ok()?;
        let at = std::env::var("NOVA_TEST_TILE_OOM_BLOCK")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(36);
        eprintln!("test hook: GPU prompt tiles above {above} tokens fail at block {at}");
        Some((above, at))
    });
    matches!(*hook, Some((above, at)) if block == at && lanes > above)
}

/// r10.5: a GPU tile call could not run for lack of VRAM. The kind is
/// `OutOfMemory` so `Forward::advance_prompt` can rewind and retry the tile.
pub(in super::super) fn vram_unavailable(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, what.to_string())
}

impl ExpertTile {
    pub(in super::super) fn new() -> Self {
        Self {
            streams: vec![vec![0.0; WIDE]; GROUPED_BATCH],
            inputs: vec![vec![0.0; WIDTH]; GROUPED_BATCH],
            injections: [[0.0; STREAMS]; GROUPED_BATCH],
            selected: vec![Vec::new(); GROUPED_BATCH],
            shared_weights: [0.0; GROUPED_BATCH],
            plan: Plan::new(),
            work: Work::new(),
            experts: Vec::with_capacity(GROUPED_BATCH * PICKS),
            matrices: Vec::with_capacity(GROUPED_BATCH * PICKS),
            routed: 0,
            acquired: 0,
            packed: Vec::new(),
            moe_input: Vec::new(),
            hidden_in_tile: false,
            tile_hidden: Vec::new(),
            tile_inject: Vec::new(),
            gpu_ffn: false,
            tile_logits: Vec::new(),
            tile_gate: Vec::new(),
            tile_shared: Vec::new(),
            attention_tiles: std::env::var("NOVA_GPU_ATTENTION_TILE")
                .map_or(true, |value| value != "0"),
            attention: TileScratch::default(),
            tile_branch: Vec::new(),
            gpu_experts: std::env::var("NOVA_GPU_EXPERTS").map_or(true, |value| value != "0"),
            tile_groups: Vec::new(),
            tile_lanes: Vec::new(),
            tile_out: Vec::new(),
            gpu_mix: std::env::var("NOVA_GPU_MIX").map_or(true, |value| value != "0"),
            mix_weights: Vec::new(),
            mix_slots: Vec::new(),
            mixed: false,
            resident_enabled: std::env::var("NOVA_RESIDENT").map_or(true, |value| value != "0"),
            resident: false,
            host_fresh: true,
            flat_inject: Vec::new(),
            prefetch_next: std::env::var("NOVA_PREFILL_PREFETCH")
                .map_or(true, |value| value != "0"),
            prefetch_depth: std::env::var("NOVA_PREFETCH_DEPTH")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(2)
                .clamp(1, 4),
            all_experts: (0..exp::EXPERT_COUNT as usize).collect(),
            stage_enabled: std::env::var("NOVA_GPU_STAGE").is_ok_and(|value| value == "1"),
            stage_capacity: std::env::var("NOVA_STAGE_EXPERTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 64),
            stage_block: None,
            stage_ids: vec![(u32::MAX, 0, 0); exp::EXPERT_COUNT as usize],
            stage_matrices: Vec::new(),
            tile_staged: Vec::new(),
            ple_rows: Vec::new(),
            force_cpu: false,
        }
    }

    pub(in super::super) fn counts(&self) -> (u64, u64) {
        (self.routed, self.acquired)
    }

    pub(in super::super) fn advance(
        &mut self,
        forward: &mut Forward<'_>,
        tokens: &[u32],
        mut mixer: Option<&mut Scratch>,
    ) -> io::Result<()> {
        let start = forward.position;
        let mut previous = forward.previous;
        let mut histories = [[0; exp::PLE_NGRAM - 1]; GROUPED_BATCH];
        forward.needs_reset = true;
        for (lane, &token) in tokens.iter().enumerate() {
            histories[lane] = previous;
            previous.rotate_right(1);
            previous[0] = token;
            #[cfg(feature = "cuda")]
            forward.reader.begin_token();
            forward.assign_rope(start + lane);
            forward.seed_streams(token, start + lane, None)?;
            std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
        }
        let gpu_tiles = !self.force_cpu
            && forward.reader.has_gpu()
            && std::env::var("NOVA_GPU_PREFILL").map_or(true, |value| value != "0");
        self.gpu_ffn = gpu_tiles;
        // Resident tiles: every block on the GPU, streams never leave it
        // between blocks (only for PLE and at the end).
        self.resident = gpu_tiles
            && self.resident_enabled
            && self.attention_tiles
            && self.gpu_experts
            && tokens.len() >= 2
            && (0..exp::BLOCK_COUNT).all(|block| self.gpu_ready(forward, block))
            && forward.reader.resident_gpu(tokens.len(), 1)?;
        self.host_fresh = true;
        let result = self.blocks(forward, tokens, &histories, mixer.as_deref_mut(), gpu_tiles);
        if self.resident {
            let lanes = tokens.len();
            let fetched = result.as_ref().ok().map(|_| {
                self.packed.resize(lanes * WIDE, 0.0);
                forward.reader.streams_download_gpu(lanes, &mut self.packed)
            });
            let off = forward.reader.resident_gpu(0, 0);
            self.resident = false;
            if let Some(fetched) = fetched {
                fetched?;
                self.unpack(lanes);
            }
            off?;
        }
        result?;
        forward.position = start + tokens.len();
        forward.previous = previous;
        forward.needs_reset = false;
        forward.flush_prompt_taps(start, tokens.len());
        Ok(())
    }

    fn blocks(
        &mut self,
        forward: &mut Forward<'_>,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
        mut mixer: Option<&mut Scratch>,
        gpu_tiles: bool,
    ) -> io::Result<()> {
        for block in 0..exp::BLOCK_COUNT {
            let on_gpu = gpu_tiles && self.gpu_ready(forward, block);
            if on_gpu {
                self.stage(forward, block, tokens.len());
            }
            let inputs = if on_gpu {
                self.gpu_inputs(forward, block, tokens, histories)
            } else if let Some(mixer) = mixer.as_deref_mut() {
                self.batch_inputs(forward, block, tokens, histories, mixer)
            } else {
                self.serial_inputs(forward, block, tokens, histories)
            };
            inputs.map_err(|error| {
                io::Error::new(error.kind(), format!("block {block} input: {error}"))
            })?;
            self.moe(forward, block, tokens.len()).map_err(|error| {
                io::Error::new(error.kind(), format!("block {block} grouped MoE: {error}"))
            })?;
        }
        // Give the stage VRAM back (e.g. for the output head) after the last layer.
        if gpu_tiles {
            forward.reader.stage_wait_gpu(true)?;
        }
        Ok(())
    }

    /// Start uploading the RAM-ready experts of `block` to the GPU stage so
    /// the upload overlaps the mixer; `moe` waits for it before `acquire`.
    fn stage(&mut self, forward: &mut Forward<'_>, block: u32, lanes: usize) {
        self.stage_block = None;
        if !self.stage_enabled || !self.gpu_experts || !self.gpu_ffn || lanes < 256 {
            return;
        }
        let started = Instant::now();
        let store = &forward.scratch.moe.store;
        self.stage_matrices.clear();
        for expert in 0..exp::EXPERT_COUNT as usize {
            self.stage_ids[expert].0 = u32::MAX;
            if self.stage_matrices.len() == self.stage_capacity {
                continue;
            }
            if let Some((slot, generation, matrices)) = store.ready(block, expert) {
                self.stage_ids[expert] = (self.stage_matrices.len() as u32, slot, generation);
                self.stage_matrices.push(matrices.0);
            }
        }
        if self.stage_matrices.is_empty() {
            return;
        }
        if forward
            .reader
            .expert_stage_gpu(&self.stage_matrices, self.stage_capacity)
        {
            self.stage_block = Some(block);
        } else {
            // Most likely out of VRAM: try a smaller stage from the next layer.
            self.stage_capacity = (self.stage_capacity / 2).max(16);
        }
        // Reported as `promote` (unused during prefill).
        profile::add(Phase::Promote, started);
    }

    /// Fill `packed` from `self.streams` when the GPU needs the host copy:
    /// always without resident tiles, else only after the host changed.
    fn pack_for_gpu(&mut self, lanes: usize) {
        if !self.resident || self.host_fresh {
            self.pack(lanes);
            self.host_fresh = false;
        }
    }

    /// Whether this block's tile can run on the GPU: decided before any state
    /// changes, so a refusal later is an error rather than a silent fallback.
    fn gpu_ready(&self, forward: &Forward<'_>, block: u32) -> bool {
        match &forward.layers[block as usize] {
            LayerState::Delta(state) => state.can_tile(),
            LayerState::Attention(_) => true,
        }
    }

    /// Mixers and DeltaNet blocks for the whole tile on the GPU; attention
    /// blocks keep their per-token path between two GPU mixer tiles.
    fn gpu_inputs(
        &mut self,
        forward: &mut Forward<'_>,
        block: u32,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
    ) -> io::Result<()> {
        let lanes = tokens.len();
        if test_tile_oom(block, lanes) {
            return Err(vram_unavailable("test hook: the GPU prompt path became unavailable mid-tile"));
        }
        if block == exp::PLE_LAYER {
            if self.resident && !self.host_fresh {
                // PLE runs on the host streams: fetch them, then re-upload.
                self.packed.resize(lanes * WIDE, 0.0);
                forward.reader.streams_download_gpu(lanes, &mut self.packed)?;
                self.unpack(lanes);
            }
            forward.apply_ple_tile(
                block,
                tokens,
                histories,
                &mut self.ple_rows,
                &mut self.streams,
                None,
            )?;
            if self.resident {
                forward.reader.resident_gpu(lanes, 2)?;
                self.host_fresh = true;
            }
        }
        self.pack_for_gpu(lanes);
        self.tile_hidden.resize(lanes * WIDTH, 0.0);
        self.tile_inject.resize(lanes * STREAMS, 0.0);
        let unavailable = || vram_unavailable("the GPU prompt path became unavailable mid-tile");
        let started = Instant::now();
        if let LayerState::Delta(state) = &mut forward.layers[block as usize] {
            if !state.tile(
                &mut forward.reader,
                block,
                lanes,
                &mut self.packed,
                &mut self.tile_hidden,
                &mut self.tile_inject,
            )? {
                return Err(unavailable());
            }
            profile::add(Phase::Delta, started);
            // Round 10: DFlash 2 tap rows of the prompt (the attention-side
            // mixer output is still in the GPU tile).
            forward.prompt_tap(block, lanes)?;
            if !self.resident {
                self.unpack(lanes);
            }
        } else {
            if !forward.reader.mixer_tile_gpu(
                block,
                "attn",
                lanes,
                EPS,
                &self.packed,
                &mut self.tile_hidden,
                &mut self.tile_inject,
            )? {
                return Err(unavailable());
            }
            profile::add(Phase::Mixer, started);
            profile::add(Phase::PrefillMixer, started);
            let started = Instant::now();
            let LayerState::Attention(state) = &mut forward.layers[block as usize] else {
                unreachable!("checked above");
            };
            self.tile_branch.resize(lanes * WIDTH, 0.0);
            let tiled = self.attention_tiles
                && state.tile(
                    &mut forward.reader,
                    &forward.pool,
                    block,
                    forward.position,
                    &forward.ropes,
                    lanes,
                    &self.tile_hidden,
                    &mut self.tile_branch,
                    &mut forward.scratch.attention,
                    &mut self.attention,
                )?;
            if self.resident && !tiled {
                return Err(vram_unavailable(
                    "the GPU attention tile became unavailable with resident streams",
                ));
            }
            if tiled && self.resident {
                // The attention tile already added its branch on the GPU.
                profile::add(Phase::Attention, started);
            } else if tiled {
                profile::add(Phase::Attention, started);
                for lane in 0..lanes {
                    let mut inject = [0.0; STREAMS];
                    inject
                        .copy_from_slice(&self.tile_inject[lane * STREAMS..(lane + 1) * STREAMS]);
                    add_residual(
                        &mut self.streams[lane],
                        &self.tile_branch[lane * WIDTH..(lane + 1) * WIDTH],
                        inject,
                    );
                }
            } else {
                for lane in 0..lanes {
                    std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
                    forward
                        .scratch
                        .hidden
                        .copy_from_slice(&self.tile_hidden[lane * WIDTH..(lane + 1) * WIDTH]);
                    let mut inject = [0.0; STREAMS];
                    inject
                        .copy_from_slice(&self.tile_inject[lane * STREAMS..(lane + 1) * STREAMS]);
                    forward.attention_branch(block, forward.position + lane, inject)?;
                    std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
                }
            }
            self.pack_for_gpu(lanes);
            let started = Instant::now();
            if !forward.reader.mixer_tile_gpu(
                block,
                "ffn",
                lanes,
                EPS,
                &self.packed,
                &mut self.tile_hidden,
                &mut self.tile_inject,
            )? {
                return Err(unavailable());
            }
            profile::add(Phase::Mixer, started);
            profile::add(Phase::PrefillMixer, started);
        }
        for lane in 0..lanes {
            self.inputs[lane].copy_from_slice(&self.tile_hidden[lane * WIDTH..(lane + 1) * WIDTH]);
            self.injections[lane]
                .copy_from_slice(&self.tile_inject[lane * STREAMS..(lane + 1) * STREAMS]);
        }
        self.hidden_in_tile = self.tile_hidden.len() == lanes * WIDTH;
        Ok(())
    }

    fn pack(&mut self, lanes: usize) {
        self.packed.clear();
        for stream in &self.streams[..lanes] {
            self.packed.extend_from_slice(stream);
        }
    }

    fn unpack(&mut self, lanes: usize) {
        for (lane, stream) in self.streams[..lanes].iter_mut().enumerate() {
            stream.copy_from_slice(&self.packed[lane * WIDE..(lane + 1) * WIDE]);
        }
    }

    fn serial_inputs(
        &mut self,
        forward: &mut Forward<'_>,
        block: u32,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
    ) -> io::Result<()> {
        self.hidden_in_tile = false;
        for (lane, &token) in tokens.iter().enumerate() {
            std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
            forward.attention_side(block, token, forward.position + lane, histories[lane], None)?;
            self.injections[lane] = forward.ffn_input(block)?;
            self.inputs[lane].copy_from_slice(&forward.scratch.hidden);
            std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
        }
        Ok(())
    }

    fn batch_inputs(
        &mut self,
        forward: &mut Forward<'_>,
        block: u32,
        tokens: &[u32],
        histories: &[[u32; exp::PLE_NGRAM - 1]],
        work: &mut Scratch,
    ) -> io::Result<()> {
        self.hidden_in_tile = false;
        if block == exp::PLE_LAYER {
            for (lane, &token) in tokens.iter().enumerate() {
                std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
                forward.apply_ple(block, token, histories[lane])?;
                std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
            }
        }
        for start in (0..tokens.len()).step_by(BATCH) {
            let end = (start + BATCH).min(tokens.len());
            self.mix(forward, block, "attn", work, start..end)?;
            for (slot, lane) in (start..end).enumerate() {
                std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
                forward.scratch.hidden.copy_from_slice(&work.hidden[slot]);
                forward.attention_branch(block, forward.position + lane, work.inject[slot])?;
                std::mem::swap(&mut self.streams[lane], &mut forward.scratch.streams);
            }
            self.mix(forward, block, "ffn", work, start..end)?;
            for (slot, lane) in (start..end).enumerate() {
                self.inputs[lane].copy_from_slice(&work.hidden[slot]);
                self.injections[lane] = work.inject[slot];
            }
        }
        Ok(())
    }

    fn mix(
        &self,
        forward: &mut Forward<'_>,
        block: u32,
        part: &str,
        work: &mut Scratch,
        lanes: Range<usize>,
    ) -> io::Result<()> {
        let started = Instant::now();
        let mixer = Mixer::for_block(&forward.reader, block, part)?;
        work.mix_streams(
            &mut forward.reader,
            &forward.pool,
            &mixer,
            &self.streams[lanes],
        )?;
        profile::add(Phase::Mixer, started);
        profile::add(Phase::PrefillMixer, started);
        Ok(())
    }

    fn moe(&mut self, forward: &mut Forward<'_>, block: u32, lanes: usize) -> io::Result<()> {
        let reader = &mut forward.reader;
        let pool = &forward.pool;
        let work = &mut forward.scratch;
        let router = [
            reader.layer(block, "ffn_gate_inp.weight")?,
            reader.layer(block, "ffn_gate_inp_shexp.weight")?,
        ];
        let shared = Expert {
            gate: reader.layer(block, "ffn_gate_shexp.weight")?,
            up: reader.layer(block, "ffn_up_shexp.weight")?,
            down: reader.layer(block, "ffn_down_shexp.weight")?,
        };
        let started = Instant::now();
        // GPU tiles: router logits and the shared expert for every lane in one call.
        let experts = exp::EXPERT_COUNT as usize;
        let tiled = self.gpu_ffn && {
            if self.hidden_in_tile {
                // The GPU mixer output already holds the inputs contiguously.
                std::mem::swap(&mut self.moe_input, &mut self.tile_hidden);
                self.hidden_in_tile = false;
            } else {
                self.moe_input.clear();
                for input in &self.inputs[..lanes] {
                    self.moe_input.extend_from_slice(input);
                }
            }
            self.tile_logits.resize(lanes * experts, 0.0);
            self.tile_gate.resize(lanes, 0.0);
            self.tile_shared.resize(lanes * WIDTH, 0.0);
            reader.ffn_tile_gpu(
                block,
                lanes,
                &self.moe_input,
                &mut self.tile_logits,
                &mut self.tile_gate,
                &mut self.tile_shared,
            )?
        };
        if tiled {
            // Top-k per token is independent: spread the tile over the pool.
            const CHUNK: usize = 64;
            let selected = self.selected.as_mut_ptr() as usize;
            let failed = std::sync::atomic::AtomicBool::new(false);
            let logits = &self.tile_logits;
            pool.run(lanes.div_ceil(CHUNK), &|task, _| {
                for lane in task * CHUNK..((task + 1) * CHUNK).min(lanes) {
                    match route_topk(&logits[lane * experts..(lane + 1) * experts], PICKS, true) {
                        // SAFETY: each task owns lanes task*CHUNK.. of `selected`.
                        Ok(picks) => unsafe { *(selected as *mut Vec<Pick>).add(lane) = picks },
                        Err(_) => failed.store(true, std::sync::atomic::Ordering::Relaxed),
                    }
                }
            });
            if failed.into_inner() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "router logits"));
            }
            for lane in 0..lanes {
                self.shared_weights[lane] = sigmoid(self.tile_gate[lane]);
            }
        }
        for lane in 0..lanes {
            if tiled {
                continue;
            }
            let mut logits = [0.0; exp::EXPERT_COUNT as usize];
            let mut shared_gate = [0.0];
            reader.project_fused(
                &router,
                &self.inputs[lane],
                &mut [&mut logits, &mut shared_gate],
            )?;
            self.selected[lane] = route_topk(&logits, PICKS, true)?;
            self.shared_weights[lane] = sigmoid(shared_gate[0]);
        }
        self.plan.build(&self.selected[..lanes]);
        profile::add(Phase::Router, started);

        self.mixed = false;
        for wave in self.plan.groups.chunks(work.moe.store.capacity()) {
            self.experts.clear();
            self.experts.extend(wave.iter().map(|group| group.expert));
            let started = Instant::now();
            // Large tiles walk every layer: replace only the sweep ring so the
            // rest of the RAM tier is still there for the next prompt.
            if self.stage_block == Some(block) {
                // The stage reads RAM slots that `acquire` may reuse.
                reader.stage_wait_gpu(false)?;
            }
            let sweep = tiled && lanes >= 32;
            work.moe.store.set_sweep(sweep);
            let acquired = work
                .moe
                .store
                .acquire(pool, block, &self.experts, &mut self.matrices);
            if acquired.is_err() {
                work.moe.store.set_sweep(false);
            }
            acquired?;
            profile::add(Phase::ExpertIo, started);
            // Large GPU tiles touch nearly every expert of every layer: read the
            // next layer from the SSD while this one is uploaded and computed.
            // Slots pinned by the acquire above are never evicted by this.
            if tiled
                && self.gpu_experts
                && self.prefetch_next
                && lanes >= 256
                && block + 1 < exp::BLOCK_COUNT
            {
                for ahead in 1..=self.prefetch_depth {
                    if block + ahead < exp::BLOCK_COUNT {
                        work.moe.store.prefetch(block + ahead, &self.all_experts);
                    }
                }
            }
            work.moe.store.set_sweep(false);
            let started = Instant::now();
            if tiled && self.gpu_experts {
                // The wave's uses are one contiguous run of the sorted plan.
                let base = wave[0].uses.start;
                let end = wave[wave.len() - 1].uses.end;
                // Experts staged into the ring during the mixer go first, at their
                // ring position; the tile skips copying those already in place.
                let staged_block = self.stage_block == Some(block);
                let mut order: Vec<(u32, usize)> = Vec::with_capacity(wave.len());
                for (i, group) in wave.iter().enumerate() {
                    let (index, slot, generation) = self.stage_ids[group.expert];
                    let ok = staged_block
                        && index != u32::MAX
                        && work.moe.store.same(block, group.expert, slot, generation);
                    order.push((if ok { index } else { u32::MAX }, i));
                }
                order.sort_unstable();
                self.tile_groups.clear();
                self.tile_staged.clear();
                self.tile_lanes.clear();
                // New use index -> plan use index.
                let mut use_map: Vec<usize> = Vec::with_capacity(end - base);
                let mut next = 0u32;
                for &(key, i) in &order {
                    let group = &wave[i];
                    self.tile_staged.push(key);
                    self.tile_groups.push((self.matrices[i].0, next, group.uses.len() as u32));
                    for u in group.uses.clone() {
                        self.tile_lanes.push(self.plan.uses[u].lane as u32);
                        use_map.push(u);
                    }
                    next += group.uses.len() as u32;
                }
                // One wave holding every use: mix the top-k on the GPU, in the
                // same rank order and rounding as `Work::mix`.
                let mix = self.gpu_mix
                    && wave.len() == self.plan.groups.len()
                    && self.selected[..lanes].iter().all(|picks| picks.len() == PICKS);
                if mix {
                    self.mix_weights.clear();
                    for picks in &self.selected[..lanes] {
                        self.mix_weights.extend(picks.iter().map(|pick| pick.weight));
                    }
                    self.mix_slots.resize(lanes * PICKS, 0);
                    for (index, &u) in use_map.iter().enumerate() {
                        self.mix_slots[self.plan.uses[u].slot] = index as u32;
                    }
                    self.tile_out.resize(lanes * WIDTH, 0.0);
                } else {
                    self.tile_out.resize((end - base) * WIDTH, 0.0);
                }
                if std::env::var_os("NOVA_STAGE_DEBUG").is_some() {
                    let used = self.tile_staged.iter().filter(|&&s| s != u32::MAX).count();
                    eprintln!(
                        "stage block={block} staged_block={staged_block} groups={} used={used} cap={}",
                        self.tile_staged.len(),
                        self.stage_capacity
                    );
                }
                if !reader.experts_tile_gpu(
                    lanes,
                    &self.moe_input,
                    &self.tile_groups,
                    &self.tile_lanes,
                    mix.then_some((&self.mix_weights[..], &self.mix_slots[..], PICKS)),
                    Some(&self.tile_staged),
                    &mut self.tile_out,
                )? {
                    return Err(vram_unavailable("the GPU expert path became unavailable"));
                }
                if mix {
                    self.mixed = true;
                } else {
                    for (&u, out) in use_map.iter().zip(self.tile_out.chunks_exact(WIDTH)) {
                        let item = &self.plan.uses[u];
                        self.work.output[item.slot * WIDTH..(item.slot + 1) * WIDTH]
                            .copy_from_slice(out);
                    }
                }
                profile::add(Phase::ExpertGpuWait, started);
            } else {
                self.plan
                    .project(pool, wave, &self.matrices, &self.inputs, &mut self.work);
                profile::add(Phase::ExpertCpu, started);
            }
        }
        self.stage_block = None;
        self.routed += self.plan.uses.len() as u64;
        self.acquired += self.plan.groups.len() as u64;

        let started = Instant::now();
        if self.resident {
            if !tiled {
                return Err(vram_unavailable(
                    "the GPU router/shared tile became unavailable with resident streams",
                ));
            }
            // Same branch arithmetic as below; the residual add runs on the GPU.
            self.tile_branch.resize(lanes * WIDTH, 0.0);
            self.flat_inject.clear();
            for lane in 0..lanes {
                let branch = &mut self.tile_branch[lane * WIDTH..(lane + 1) * WIDTH];
                if self.mixed {
                    branch.copy_from_slice(&self.tile_out[lane * WIDTH..(lane + 1) * WIDTH]);
                } else {
                    self.work.mix(lane, &self.selected[lane], branch);
                }
                accumulate_expert(
                    branch,
                    &self.tile_shared[lane * WIDTH..(lane + 1) * WIDTH],
                    self.shared_weights[lane],
                );
                check_finite(branch, "non-finite residual branch")?;
                self.flat_inject.extend_from_slice(&self.injections[lane]);
            }
            reader.residual_tile_gpu(lanes, &self.tile_branch, &self.flat_inject)?;
            profile::add(Phase::Shared, started);
            return Ok(());
        }
        for lane in 0..lanes {
            if self.mixed {
                work.branch
                    .copy_from_slice(&self.tile_out[lane * WIDTH..(lane + 1) * WIDTH]);
            } else {
                self.work.mix(lane, &self.selected[lane], &mut work.branch);
            }
            if tiled {
                accumulate_expert(
                    &mut work.branch,
                    &self.tile_shared[lane * WIDTH..(lane + 1) * WIDTH],
                    self.shared_weights[lane],
                );
            } else {
                work.moe.project_expert(
                    reader,
                    &shared,
                    0,
                    exp::SHARED_EXPERT_WIDTH as usize,
                    &self.inputs[lane],
                )?;
                accumulate_expert(
                    &mut work.branch,
                    &work.moe.expert,
                    self.shared_weights[lane],
                );
            }
            add_residual(&mut self.streams[lane], &work.branch, self.injections[lane]);
            check_finite(&self.streams[lane], "non-finite residual")?;
        }
        profile::add(Phase::Shared, started);
        Ok(())
    }
}

struct Use {
    expert: usize,
    lane: usize,
    slot: usize,
}

struct Group {
    expert: usize,
    uses: Range<usize>,
}

struct Plan {
    uses: Vec<Use>,
    groups: Vec<Group>,
}

impl Plan {
    fn new() -> Self {
        Self {
            uses: Vec::with_capacity(GROUPED_BATCH * PICKS),
            groups: Vec::with_capacity(GROUPED_BATCH * PICKS),
        }
    }

    fn build(&mut self, selected: &[Vec<Pick>]) {
        self.uses.clear();
        self.groups.clear();
        for (lane, selected) in selected.iter().enumerate() {
            self.uses
                .extend(selected.iter().enumerate().map(|(rank, pick)| Use {
                    expert: pick.expert,
                    lane,
                    slot: lane * PICKS + rank,
                }));
        }
        self.uses.sort_unstable_by_key(|pick| pick.expert);
        let mut at = 0;
        for group in self.uses.chunk_by(|a, b| a.expert == b.expert) {
            let end = at + group.len();
            self.groups.push(Group {
                expert: group[0].expert,
                uses: at..end,
            });
            at = end;
        }
    }

    fn project(
        &self,
        pool: &Pool,
        wave: &[Group],
        matrices: &[Matrices],
        inputs: &[Vec<f32>],
        work: &mut Work,
    ) {
        let fast = q8::has_fast_kernels();
        let input_blocks = WIDTH / q8::BLOCK_ELEMS;
        let input_stride = input_blocks * q8::BLOCK_BYTES;
        let activation = SyncPtr(work.activation.as_mut_ptr());
        let gate_tiles = MIDDLE / GATE_ROWS;
        pool.run(wave.len() * gate_tiles, &|task, _| {
            let group = task / gate_tiles;
            let first = (task % gate_tiles) * GATE_ROWS;
            let [gate, up, _] = matrices[group].0;
            let uses = &self.uses[wave[group].uses.clone()];
            for row in first..first + GATE_ROWS {
                // Visit the same weight rows for all consumers while they are hot.
                for item in uses {
                    let input = inputs[item.lane].as_ptr();
                    // SAFETY: the acquired matrices stay pinned until both jobs finish.
                    // Each (consumer slot, row) belongs to one task.
                    unsafe {
                        let g = q8::dot_row_raw(
                            fast,
                            gate.add(row * input_stride),
                            input,
                            input_blocks,
                        );
                        let u =
                            q8::dot_row_raw(fast, up.add(row * input_stride), input, input_blocks);
                        *activation.get().add(item.slot * MIDDLE + row) = silu(g) * u;
                    }
                }
            }
        });

        let output = SyncPtr(work.output.as_mut_ptr());
        let activation = &work.activation;
        let mid_blocks = MIDDLE / q8::BLOCK_ELEMS;
        let mid_stride = mid_blocks * q8::BLOCK_BYTES;
        let down_tiles = WIDTH / DOWN_ROWS;
        pool.run(wave.len() * down_tiles, &|task, _| {
            let group = task / down_tiles;
            let first = (task % down_tiles) * DOWN_ROWS;
            let down = matrices[group].0[2];
            let uses = &self.uses[wave[group].uses.clone()];
            for row in first..first + DOWN_ROWS {
                for item in uses {
                    // SAFETY: the gate/up job completed. Each task writes distinct output rows.
                    unsafe {
                        *output.get().add(item.slot * WIDTH + row) = q8::dot_row_raw(
                            fast,
                            down.add(row * mid_stride),
                            activation.as_ptr().add(item.slot * MIDDLE),
                            mid_blocks,
                        );
                    }
                }
            }
        });
    }
}

struct Work {
    activation: Vec<f32>,
    output: Vec<f32>,
}

impl Work {
    fn new() -> Self {
        Self {
            activation: vec![0.0; GROUPED_BATCH * PICKS * MIDDLE],
            output: vec![0.0; GROUPED_BATCH * PICKS * WIDTH],
        }
    }

    fn mix(&self, lane: usize, selected: &[Pick], output: &mut [f32]) {
        output.fill(0.0);
        for (rank, pick) in selected.iter().enumerate() {
            let at = (lane * PICKS + rank) * WIDTH;
            accumulate_expert(output, &self.output[at..at + WIDTH], pick.weight);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::experts::{CpuExperts, MATRIX_BYTES};
    use super::*;

    #[test]
    fn grouped_waves_reuse_experts_and_preserve_rank_order() {
        let pool = Pool::new(4);
        let weights: Vec<[Vec<u8>; 3]> = (0..3)
            .map(|expert| {
                std::array::from_fn(|matrix| {
                    let mut bytes = vec![0; MATRIX_BYTES];
                    for (i, block) in bytes.chunks_exact_mut(q8::BLOCK_BYTES).enumerate() {
                        block[..2].copy_from_slice(&0x1800_u16.to_le_bytes());
                        for (j, weight) in block[2..].iter_mut().enumerate() {
                            *weight = ((7 * expert + matrix * 17 + i * 13 + j * 31) % 29) as u8;
                        }
                    }
                    bytes
                })
            })
            .collect();
        let matrices: Vec<_> = weights
            .iter()
            .map(|w| Matrices(std::array::from_fn(|i| w[i].as_ptr())))
            .collect();
        let inputs: Vec<Vec<f32>> = (0..3)
            .map(|lane| {
                (0..WIDTH)
                    .map(|i| ((i * 13 + lane * 7) % 37) as f32 * 0.0625 - 1.0)
                    .collect()
            })
            .collect();
        let selected: Vec<Vec<Pick>> = [[2, 0, 1], [1, 0, 2], [0, 2, 1]]
            .into_iter()
            .map(|order| {
                order
                    .into_iter()
                    .zip([0.625, 0.25, 0.125])
                    .map(|(expert, weight)| Pick { expert, weight })
                    .collect()
            })
            .collect();
        let mut plan = Plan::new();
        let mut work = Work::new();
        plan.build(&selected);
        assert_eq!((plan.uses.len(), plan.groups.len()), (9, 3));
        for wave in plan.groups.chunks(2) {
            let wave_matrices: Vec<_> = wave.iter().map(|group| matrices[group.expert]).collect();
            plan.project(&pool, wave, &wave_matrices, &inputs, &mut work);
        }
        let mut baseline = CpuExperts::new();
        let mut expected = vec![0.0; WIDTH];
        let mut actual = vec![0.0; WIDTH];
        for (lane, picks) in selected.iter().enumerate() {
            let experts: Vec<_> = picks.iter().map(|pick| matrices[pick.expert]).collect();
            let weights: Vec<_> = picks.iter().map(|pick| pick.weight).collect();
            baseline.compute(&pool, &experts, &weights, &inputs[lane], &mut expected);
            work.mix(lane, picks, &mut actual);
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// r10.5: the CPU grouped expert path gives every token the same bits
    /// whether it runs in one tile or in halved tiles (the fallback ladder
    /// halves tiles, and the CPU rung uses this path).
    #[test]
    fn halved_tiles_give_the_same_expert_rows() {
        let pool = Pool::new(4);
        let weights: Vec<[Vec<u8>; 3]> = (0..4)
            .map(|expert| {
                std::array::from_fn(|matrix| {
                    let mut bytes = vec![0; MATRIX_BYTES];
                    for (i, block) in bytes.chunks_exact_mut(q8::BLOCK_BYTES).enumerate() {
                        block[..2].copy_from_slice(&0x1c00_u16.to_le_bytes());
                        for (j, weight) in block[2..].iter_mut().enumerate() {
                            *weight = ((5 * expert + matrix * 11 + i * 7 + j * 3) % 31) as u8;
                        }
                    }
                    bytes
                })
            })
            .collect();
        let matrices: Vec<_> = weights
            .iter()
            .map(|w| Matrices(std::array::from_fn(|i| w[i].as_ptr())))
            .collect();
        let lanes = 8;
        let inputs: Vec<Vec<f32>> = (0..lanes)
            .map(|lane| (0..WIDTH).map(|i| ((i * 11 + lane * 5) % 41) as f32 * 0.05 - 1.0).collect())
            .collect();
        let selected: Vec<Vec<Pick>> = (0..lanes)
            .map(|lane| {
                (0..3)
                    .map(|rank| Pick { expert: (lane + rank * 3) % 4, weight: [0.5, 0.3, 0.2][rank] })
                    .collect()
            })
            .collect();
        let run = |range: std::ops::Range<usize>| -> Vec<Vec<f32>> {
            let mut plan = Plan::new();
            let mut work = Work::new();
            plan.build(&selected[range.clone()]);
            let wave_matrices: Vec<_> = plan.groups.iter().map(|g| matrices[g.expert]).collect();
            plan.project(&pool, &plan.groups, &wave_matrices, &inputs[range.clone()], &mut work);
            (0..range.len())
                .map(|lane| {
                    let mut out = vec![0.0; WIDTH];
                    work.mix(lane, &selected[range.start + lane], &mut out);
                    out
                })
                .collect()
        };
        let whole = run(0..lanes);
        let mut halves = run(0..lanes / 2);
        halves.extend(run(lanes / 2..lanes));
        let mut quarters = Vec::new();
        for start in (0..lanes).step_by(2) {
            quarters.extend(run(start..start + 2));
        }
        for split in [&halves, &quarters] {
            for (a, b) in whole.iter().zip(split.iter()) {
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }
}
