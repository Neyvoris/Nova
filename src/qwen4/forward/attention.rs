use super::{dot, exp, reader::Reader, EPS};
use crate::{
    ops::{rms_norm_in_place, sigmoid},
    pool::{Pool, SyncPtr},
    profile::{self, Phase},
};
use std::{
    io,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub(super) const QUERY_HEADS: usize = exp::ATTENTION_HEADS;
const KV_HEADS: usize = exp::ATTENTION_KV_HEADS;
pub(super) const HEAD_WIDTH: usize = exp::ATTENTION_HEAD_WIDTH;
pub(super) const KV_WIDTH: usize = KV_HEADS * HEAD_WIDTH;
const INDEX_HEADS: usize = exp::INDEXER_HEADS;
const INDEX_WIDTH: usize = exp::INDEXER_HEAD_WIDTH;
const POOL: usize = exp::INDEXER_POOL_WIDTH;
const TOP_POOLS: usize = exp::INDEXER_TOKEN_BUDGET / POOL;
const ROPE_HALF: usize = exp::ROPE_WIDTH / 2;
pub(super) const SELECTION_LIMIT: usize = TOP_POOLS * POOL + POOL - 1;
pub(super) const PARALLEL_ROWS: usize = 512;

pub(super) struct State {
    keys: Vec<f32>,
    values: Vec<f32>,
    pools: Vec<f32>,
    partial_sum: [f32; INDEX_WIDTH],
}

/// Round 9: see `State::mark`.
pub(super) struct Mark {
    keys: usize,
    values: usize,
    pools: usize,
    partial_sum: [f32; INDEX_WIDTH],
}

impl Mark {
    /// Round 11: a mark inside a multi-point snapshot file.
    pub(super) fn write(&self, out: &mut dyn std::io::Write) -> io::Result<()> {
        use super::snapshot::{put_f32s, put_u64};
        put_u64(out, self.keys as u64)?;
        put_u64(out, self.values as u64)?;
        put_u64(out, self.pools as u64)?;
        put_f32s(out, &self.partial_sum)
    }

    pub(super) fn read(input: &mut dyn std::io::Read) -> io::Result<Self> {
        use super::snapshot::{bad, get_f32s, get_u64};
        let keys = get_u64(input)? as usize;
        let values = get_u64(input)? as usize;
        let pools = get_u64(input)? as usize;
        let partial = get_f32s(input)?;
        if partial.len() != INDEX_WIDTH {
            return Err(bad("attention mark shape"));
        }
        let mut partial_sum = [0.0; INDEX_WIDTH];
        partial_sum.copy_from_slice(&partial);
        Ok(Self { keys, values, pools, partial_sum })
    }
}

pub(super) struct Scratch {
    query_gate: Vec<f32>,
    output: Vec<f32>,
    selection: Vec<usize>,
    ranked: Vec<(usize, f32)>,
    logits: Vec<f32>,
    packed_qsa: bool,
    /// Decode attention with the query heads of a KV head as SIMD lanes
    /// (`attend_grouped`, bit-identical to `attend`). NOVA_GROUPED_ATTENTION=0 = old path.
    grouped: bool,
    /// NOVA_ATTENTION_CHECK=1: run both paths and report any bit difference.
    check: bool,
}

/// Buffers reused by `State::tile`.
#[derive(Default)]
pub(super) struct TileScratch {
    projected: Vec<f32>,
    query_gate: Vec<f32>,
    selection: Vec<u32>,
    counts: Vec<u32>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        let mut scratch = Self::with_parallel(
            std::env::var("NOVA_PARALLEL_ATTENTION").is_ok_and(|value| value == "1"),
        );
        scratch.packed_qsa = std::env::var("NOVA_PACKED_QSA").map_or(true, |value| value != "0");
        scratch.grouped = std::env::var("NOVA_GROUPED_ATTENTION").map_or(true, |value| value != "0");
        scratch.check = std::env::var("NOVA_ATTENTION_CHECK").is_ok_and(|value| value == "1");
        scratch
    }

    fn with_parallel(parallel: bool) -> Self {
        Self {
            query_gate: vec![0.0; 2 * QUERY_HEADS * HEAD_WIDTH],
            output: vec![0.0; QUERY_HEADS * HEAD_WIDTH],
            selection: Vec::with_capacity(SELECTION_LIMIT),
            ranked: Vec::new(),
            logits: vec![
                0.0;
                if parallel {
                    QUERY_HEADS * SELECTION_LIMIT
                } else {
                    SELECTION_LIMIT
                }
            ],
            packed_qsa: false,
            grouped: false,
            check: false,
        }
    }

    fn parallel(&self, pool: &Pool) -> bool {
        self.logits.len() > SELECTION_LIMIT && pool.threads() > 1
    }
}

impl State {
    pub(super) fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            pools: Vec::new(),
            partial_sum: [0.0; INDEX_WIDTH],
        }
    }

    pub(super) fn save(&self, out: &mut dyn std::io::Write) -> io::Result<()> {
        super::snapshot::put_f32s(out, &self.keys)?;
        super::snapshot::put_f32s(out, &self.values)?;
        super::snapshot::put_f32s(out, &self.pools)?;
        super::snapshot::put_f32s(out, &self.partial_sum)
    }

    pub(super) fn load(&mut self, input: &mut dyn std::io::Read) -> io::Result<()> {
        self.keys = super::snapshot::get_f32s(input)?;
        self.values = super::snapshot::get_f32s(input)?;
        self.pools = super::snapshot::get_f32s(input)?;
        let partial = super::snapshot::get_f32s(input)?;
        if partial.len() != self.partial_sum.len() || self.keys.len() != self.values.len() {
            return Err(super::snapshot::bad("attention state shape"));
        }
        self.partial_sum.copy_from_slice(&partial);
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.pools.clear();
        self.partial_sum.fill(0.0);
    }

    /// Round 9: the cache lengths and running pool sum, for rolling back
    /// tokens a speculative verify pass appended but did not accept.
    pub(super) fn mark(&self) -> Mark {
        Mark {
            keys: self.keys.len(),
            values: self.values.len(),
            pools: self.pools.len(),
            partial_sum: self.partial_sum,
        }
    }

    /// Round 11: true when `mark` lies inside this cache (restoring it only
    /// truncates). A mark read from a snapshot file is checked before use.
    pub(super) fn fits(&self, mark: &Mark) -> bool {
        mark.keys <= self.keys.len() && mark.values <= self.values.len() && mark.pools <= self.pools.len()
    }

    /// Round 9: return to a state recorded by `mark` (only ever shrinks).
    pub(super) fn restore(&mut self, mark: &Mark) {
        self.keys.truncate(mark.keys);
        self.values.truncate(mark.values);
        self.pools.truncate(mark.pools);
        self.partial_sum = mark.partial_sum;
    }

    pub(super) fn cache_bytes(&self) -> (usize, usize) {
        let buffers = [&self.keys, &self.values, &self.pools];
        let used = buffers.iter().map(|buffer| buffer.len()).sum::<usize>();
        let reserved = buffers
            .iter()
            .map(|buffer| buffer.capacity())
            .sum::<usize>();
        (used * size_of::<f32>(), reserved * size_of::<f32>())
    }

    pub(super) fn apply(
        &mut self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        position: usize,
        ropes: &[[u32; 3]],
        input: &[f32],
        output: &mut [f32],
        work: &mut Scratch,
    ) -> io::Result<()> {
        let t_proj = Instant::now();
        let rope = Rope::at3(ropes[position]);
        let mut k = [0.0; KV_WIDTH];
        let mut v = [0.0; KV_WIDTH];
        let mut index_key = [0.0; INDEX_WIDTH];
        let tensors = [
            rd.layer(block, "attn_q.weight")?,
            rd.layer(block, "attn_k.weight")?,
            rd.layer(block, "attn_v.weight")?,
            rd.layer(block, "indexer.k_proj.weight")?,
        ];
        rd.project_fused(
            &tensors,
            input,
            &mut [&mut work.query_gate, &mut k, &mut v, &mut index_key],
        )?;
        let mut gamma = [0.0; HEAD_WIDTH];
        rd.layer_values(block, "attn_q_norm.weight", &mut gamma)?;
        for pair in work.query_gate.chunks_exact_mut(2 * HEAD_WIDTH) {
            let query = &mut pair[..HEAD_WIDTH];
            rms_norm_in_place(query, &gamma, EPS)?;
            rope.apply(query);
        }

        rd.layer_values(block, "attn_k_norm.weight", &mut gamma)?;
        for head in k.chunks_exact_mut(HEAD_WIDTH) {
            rms_norm_in_place(head, &gamma, EPS)?;
            rope.apply(head);
        }
        self.keys.try_reserve(KV_WIDTH).map_err(io::Error::other)?;
        self.values
            .try_reserve(KV_WIDTH)
            .map_err(io::Error::other)?;
        self.keys.extend_from_slice(&k);
        self.values.extend_from_slice(&v);

        profile::add(Phase::AttProj, t_proj);
        let t_select = Instant::now();
        self.record_pool(rd, block, position, ropes, &index_key)?;
        self.select(rd, pool, block, position, input, &rope, work)?;
        profile::add(Phase::AttSelect, t_select);
        let t_attend = Instant::now();
        #[cfg(feature = "cuda")]
        let attended = rd.attention_gpu(
            &self.keys,
            &self.values,
            &work.selection,
            &work.query_gate,
            &mut work.output,
        );
        #[cfg(not(feature = "cuda"))]
        let attended = false;
        if !attended {
            if work.grouped && work.parallel(pool) {
                if work.check {
                    self.attend(pool, work)?;
                    let reference = work.output.clone();
                    self.attend_grouped(pool, work)?;
                    let differ = reference
                        .iter()
                        .zip(&work.output)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    if differ > 0 {
                        eprintln!("attention check: block {block} pos {position}: {differ} values differ");
                    }
                } else {
                    self.attend_grouped(pool, work)?;
                }
            } else {
                self.attend(pool, work)?;
            }
        }
        profile::add(Phase::AttAttend, t_attend);
        let t_out = Instant::now();
        let done = rd.project_layer(block, "attn_output.weight", &work.output, output);
        profile::add(Phase::AttOut, t_out);
        done
    }

    /// `apply` for a prompt tile of `tokens` consecutive positions starting at
    /// `first`: projections and attention run on the GPU in two round trips,
    /// while norms, RoPE, KV append and row selection stay on the CPU in token
    /// order. Returns false (with no state changed) when the GPU path is
    /// unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tile(
        &mut self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        first: usize,
        ropes: &[[u32; 3]],
        tokens: usize,
        inputs: &[f32],
        outputs: &mut [f32],
        work: &mut Scratch,
        tile: &mut TileScratch,
    ) -> io::Result<bool> {
        const QG: usize = 2 * QUERY_HEADS * HEAD_WIDTH;
        const ROW: usize = QG + 2 * KV_WIDTH + INDEX_WIDTH + INDEX_HEADS * INDEX_WIDTH;
        let tensors = [
            rd.layer(block, "attn_q.weight")?,
            rd.layer(block, "attn_k.weight")?,
            rd.layer(block, "attn_v.weight")?,
            rd.layer(block, "indexer.k_proj.weight")?,
            rd.layer(block, "indexer.q_proj.weight")?,
        ];
        tile.projected.resize(tokens * ROW, 0.0);
        if !rd.project_tile_gpu(&tensors, tokens, inputs, &mut tile.projected)? {
            return Ok(false);
        }
        let mut q_gamma = [0.0; HEAD_WIDTH];
        let mut k_gamma = [0.0; HEAD_WIDTH];
        let mut iq_gamma = [0.0; INDEX_WIDTH];
        rd.layer_values(block, "attn_q_norm.weight", &mut q_gamma)?;
        rd.layer_values(block, "attn_k_norm.weight", &mut k_gamma)?;
        rd.layer_values(block, "indexer.q_norm.weight", &mut iq_gamma)?;
        tile.query_gate.resize(tokens * QG, 0.0);
        tile.selection.resize(tokens * SELECTION_LIMIT, 0);
        tile.counts.resize(tokens, 0);
        self.keys
            .try_reserve(tokens * KV_WIDTH)
            .map_err(io::Error::other)?;
        self.values
            .try_reserve(tokens * KV_WIDTH)
            .map_err(io::Error::other)?;
        for t in 0..tokens {
            let position = first + t;
            let rope = Rope::at3(ropes[position]);
            let row = &mut tile.projected[t * ROW..(t + 1) * ROW];
            let (query_gate, rest) = row.split_at_mut(QG);
            let (k, rest) = rest.split_at_mut(KV_WIDTH);
            let (v, rest) = rest.split_at_mut(KV_WIDTH);
            let (index_key, queries) = rest.split_at_mut(INDEX_WIDTH);
            for pair in query_gate.chunks_exact_mut(2 * HEAD_WIDTH) {
                let query = &mut pair[..HEAD_WIDTH];
                rms_norm_in_place(query, &q_gamma, EPS)?;
                rope.apply(query);
            }
            tile.query_gate[t * QG..(t + 1) * QG].copy_from_slice(query_gate);
            for head in k.chunks_exact_mut(HEAD_WIDTH) {
                rms_norm_in_place(head, &k_gamma, EPS)?;
                rope.apply(head);
            }
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
            let index_key: &[f32; INDEX_WIDTH] = (&*index_key).try_into().expect("width");
            self.record_pool(rd, block, position, ropes, index_key)?;
            // Pools visible to this token; ranked below, in parallel.
            let _ = queries;
            tile.counts[t] = (self.pools.len() / INDEX_WIDTH) as u32;
        }
        // Row selection is independent per token once its pools are known:
        // the same scoring and tie-breaking as `rank`/`select_rows`.
        let started = Instant::now();
        let failed = std::sync::atomic::AtomicBool::new(false);
        let selection = SyncPtr(tile.selection.as_mut_ptr());
        let counts = SyncPtr(tile.counts.as_mut_ptr());
        let projected = &tile.projected;
        let packed_qsa = work.packed_qsa;
        let pools = &self.pools;
        const CHUNK: usize = 8;
        pool.run(tokens.div_ceil(CHUNK), &|task, _| {
            let mut ranked: Vec<(usize, f32)> = Vec::new();
            let mut rows: Vec<usize> = Vec::with_capacity(SELECTION_LIMIT);
            let scale = (INDEX_WIDTH as f32).sqrt().recip();
            for t in task * CHUNK..((task + 1) * CHUNK).min(tokens) {
                let position = first + t;
                let visible = position + 1;
                // SAFETY: each task owns tokens t of `counts` and `selection`.
                let count = unsafe { *counts.get().add(t) } as usize;
                rows.clear();
                if count <= TOP_POOLS {
                    rows.extend(0..visible);
                } else {
                    let at = t * ROW + QG + 2 * KV_WIDTH + INDEX_WIDTH;
                    let mut queries = [0.0f32; INDEX_HEADS * INDEX_WIDTH];
                    queries.copy_from_slice(&projected[at..at + INDEX_HEADS * INDEX_WIDTH]);
                    let rope = Rope::at3(ropes[position]);
                    for head in queries.chunks_exact_mut(INDEX_WIDTH) {
                        if rms_norm_in_place(head, &iq_gamma, EPS).is_err() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        rope.apply(head);
                    }
                    let packed = packed_qsa.then(|| pack_index_queries(&queries));
                    ranked.clear();
                    ranked.extend((0..count).map(|index| {
                        let key = &pools[index * INDEX_WIDTH..(index + 1) * INDEX_WIDTH];
                        let score = match &packed {
                            Some(packed) => packed_index_score(packed, key, scale),
                            None => index_score(&queries, key, scale),
                        };
                        (index, score)
                    }));
                    if ranked.iter().any(|&(_, score)| !score.is_finite()) {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    select_rows(&mut ranked, visible, &mut rows);
                }
                // SAFETY: as above; rows.len() <= SELECTION_LIMIT.
                unsafe {
                    let slots = selection.get().add(t * SELECTION_LIMIT);
                    for (i, &row) in rows.iter().enumerate() {
                        *slots.add(i) = row as u32;
                    }
                    *counts.get().add(t) = rows.len() as u32;
                }
            }
        });
        profile::add(Phase::AttentionRank, started);
        if failed.into_inner() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "non-finite QSA score"));
        }
        let gpu = rd.attention_tile_gpu(
            block,
            tokens,
            &self.keys,
            &self.values,
            &tile.query_gate,
            &tile.selection,
            &tile.counts,
            outputs,
        )?;
        if !gpu {
            // KV state already advanced: finish these tokens on the CPU.
            for t in 0..tokens {
                work.query_gate
                    .copy_from_slice(&tile.query_gate[t * QG..(t + 1) * QG]);
                let count = tile.counts[t] as usize;
                work.selection.clear();
                work.selection.extend(
                    tile.selection[t * SELECTION_LIMIT..t * SELECTION_LIMIT + count]
                        .iter()
                        .map(|&row| row as usize),
                );
                self.attend(pool, work)?;
                rd.project_layer(
                    block,
                    "attn_output.weight",
                    &work.output,
                    &mut outputs[t * 2048..(t + 1) * 2048],
                )?;
            }
        }
        Ok(true)
    }

    /// Round 10 verify lanes: `apply` for `tokens` consecutive positions
    /// starting at `first`, with the per-token decode arithmetic. The five
    /// input projections of all lanes run as one exact GPU tile (same sums as
    /// the per-token matvec), then each lane appends its K/V and pool in
    /// token order, records `marks` (state after that lane, for rollback),
    /// selects rows and attends exactly as decode does; the output
    /// projections of all lanes run as one exact tile again. Returns false
    /// with no state changed when the GPU tile is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lanes(
        &mut self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        first: usize,
        ropes: &[[u32; 3]],
        tokens: usize,
        inputs: &[f32],
        outputs: &mut [f32],
        work: &mut Scratch,
        tile: &mut TileScratch,
        marks: &mut Vec<Mark>,
    ) -> io::Result<bool> {
        const QG: usize = 2 * QUERY_HEADS * HEAD_WIDTH;
        const ROW: usize = QG + 2 * KV_WIDTH + INDEX_WIDTH + INDEX_HEADS * INDEX_WIDTH;
        const OUT: usize = QUERY_HEADS * HEAD_WIDTH;
        let t_proj = Instant::now();
        let tensors = [
            rd.layer(block, "attn_q.weight")?,
            rd.layer(block, "attn_k.weight")?,
            rd.layer(block, "attn_v.weight")?,
            rd.layer(block, "indexer.k_proj.weight")?,
            rd.layer(block, "indexer.q_proj.weight")?,
        ];
        tile.projected.resize(tokens * ROW, 0.0);
        if !rd.exact_gemm_gpu(true)? {
            return Ok(false);
        }
        let projected = rd.project_tile_gpu(&tensors, tokens, inputs, &mut tile.projected);
        rd.exact_gemm_gpu(false)?;
        if !projected? {
            return Ok(false);
        }
        let mut q_gamma = [0.0; HEAD_WIDTH];
        let mut k_gamma = [0.0; HEAD_WIDTH];
        let mut iq_gamma = [0.0; INDEX_WIDTH];
        rd.layer_values(block, "attn_q_norm.weight", &mut q_gamma)?;
        rd.layer_values(block, "attn_k_norm.weight", &mut k_gamma)?;
        rd.layer_values(block, "indexer.q_norm.weight", &mut iq_gamma)?;
        self.keys.try_reserve(tokens * KV_WIDTH).map_err(io::Error::other)?;
        self.values.try_reserve(tokens * KV_WIDTH).map_err(io::Error::other)?;
        tile.query_gate.resize(tokens * OUT, 0.0);
        profile::add(Phase::AttProj, t_proj);
        marks.clear();
        for t in 0..tokens {
            let position = first + t;
            let rope = Rope::at3(ropes[position]);
            let row = &mut tile.projected[t * ROW..(t + 1) * ROW];
            let (query_gate, rest) = row.split_at_mut(QG);
            let (k, rest) = rest.split_at_mut(KV_WIDTH);
            let (v, rest) = rest.split_at_mut(KV_WIDTH);
            let (index_key, queries) = rest.split_at_mut(INDEX_WIDTH);
            for pair in query_gate.chunks_exact_mut(2 * HEAD_WIDTH) {
                let query = &mut pair[..HEAD_WIDTH];
                rms_norm_in_place(query, &q_gamma, EPS)?;
                rope.apply(query);
            }
            work.query_gate.copy_from_slice(query_gate);
            for head in k.chunks_exact_mut(HEAD_WIDTH) {
                rms_norm_in_place(head, &k_gamma, EPS)?;
                rope.apply(head);
            }
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
            let t_select = Instant::now();
            let index_key: &[f32; INDEX_WIDTH] = (&*index_key).try_into().expect("width");
            self.record_pool(rd, block, position, ropes, index_key)?;
            marks.push(self.mark());
            // Row selection as `select`, with the indexer queries of the tile.
            let count = self.pools.len() / INDEX_WIDTH;
            let visible = position + 1;
            work.selection.clear();
            if count <= TOP_POOLS {
                work.selection.extend(0..visible);
            } else {
                for head in queries.chunks_exact_mut(INDEX_WIDTH) {
                    rms_norm_in_place(head, &iq_gamma, EPS)?;
                    rope.apply(head);
                }
                let started = Instant::now();
                self.rank(pool, queries, work)?;
                select_rows(&mut work.ranked, visible, &mut work.selection);
                profile::add(Phase::AttentionRank, started);
            }
            profile::add(Phase::AttSelect, t_select);
            let t_attend = Instant::now();
            self.attend_decode(rd, pool, work)?;
            profile::add(Phase::AttAttend, t_attend);
            tile.query_gate[t * OUT..(t + 1) * OUT].copy_from_slice(&work.output);
        }
        let t_out = Instant::now();
        let out_tensor = [rd.layer(block, "attn_output.weight")?];
        let tiled = rd.exact_gemm_gpu(true)? && {
            let done = rd.project_tile_gpu(&out_tensor, tokens, &tile.query_gate, outputs);
            rd.exact_gemm_gpu(false)?;
            done?
        };
        if !tiled {
            for t in 0..tokens {
                rd.project_layer(
                    block,
                    "attn_output.weight",
                    &tile.query_gate[t * OUT..(t + 1) * OUT],
                    &mut outputs[t * 2048..(t + 1) * 2048],
                )?;
            }
        }
        profile::add(Phase::AttOut, t_out);
        Ok(true)
    }

    /// The attention of one decode token over `work.selection`, with the
    /// same kernel choice as `apply`.
    fn attend_decode(&self, rd: &mut Reader<'_>, pool: &Pool, work: &mut Scratch) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        let attended = rd.attention_gpu(
            &self.keys,
            &self.values,
            &work.selection,
            &work.query_gate,
            &mut work.output,
        );
        #[cfg(not(feature = "cuda"))]
        let attended = {
            let _ = rd;
            false
        };
        if !attended {
            if work.grouped && work.parallel(pool) {
                self.attend_grouped(pool, work)?;
            } else {
                self.attend(pool, work)?;
            }
        }
        Ok(())
    }

    fn record_pool(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        position: usize,
        ropes: &[[u32; 3]],
        key: &[f32; INDEX_WIDTH],
    ) -> io::Result<()> {
        for (sum, &x) in self.partial_sum.iter_mut().zip(key) {
            *sum += x;
        }
        if (position + 1) % POOL == 0 {
            let mut gamma = [0.0; INDEX_WIDTH];
            rd.layer_values(block, "indexer.k_norm.weight", &mut gamma)?;
            for value in &mut self.partial_sum {
                *value /= POOL as f32;
            }
            rms_norm_in_place(&mut self.partial_sum, &gamma, EPS)?;
            // The pooled key takes the RoPE position of the pool's first member.
            Rope::at3(ropes[position + 1 - POOL]).apply(&mut self.partial_sum);
            self.pools
                .try_reserve(INDEX_WIDTH)
                .map_err(io::Error::other)?;
            self.pools.extend_from_slice(&self.partial_sum);
            self.partial_sum.fill(0.0);
        }
        Ok(())
    }

    fn select(
        &self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        position: usize,
        input: &[f32],
        rope: &Rope,
        work: &mut Scratch,
    ) -> io::Result<()> {
        let count = self.pools.len() / INDEX_WIDTH;
        let tokens = position + 1;
        debug_assert_eq!(count, tokens / POOL);
        work.selection.clear();
        if count <= TOP_POOLS {
            work.selection.extend(0..tokens);
            return Ok(());
        }

        let mut queries = [0.0; INDEX_HEADS * INDEX_WIDTH];
        let mut gamma = [0.0; INDEX_WIDTH];
        rd.project_layer(block, "indexer.q_proj.weight", input, &mut queries)?;
        rd.layer_values(block, "indexer.q_norm.weight", &mut gamma)?;
        for head in queries.chunks_exact_mut(INDEX_WIDTH) {
            rms_norm_in_place(head, &gamma, EPS)?;
            rope.apply(head);
        }
        let started = Instant::now();
        self.rank(pool, &queries, work)?;
        select_rows(&mut work.ranked, tokens, &mut work.selection);
        profile::add(Phase::AttentionRank, started);
        Ok(())
    }

    fn rank(&self, pool: &Pool, queries: &[f32], work: &mut Scratch) -> io::Result<()> {
        let count = self.pools.len() / INDEX_WIDTH;
        let parallel = work.parallel(pool);
        work.ranked
            .try_reserve(count.saturating_sub(work.ranked.len()))
            .map_err(io::Error::other)?;
        work.ranked.resize(count, (0, 0.0));
        let scale = (INDEX_WIDTH as f32).sqrt().recip();
        let packed = work.packed_qsa.then(|| pack_index_queries(queries));
        let score_range = |start: usize, ranked: &mut [(usize, f32)]| {
            for (offset, candidate) in ranked.iter_mut().enumerate() {
                let index = start + offset;
                let at = index * INDEX_WIDTH;
                let key = &self.pools[at..at + INDEX_WIDTH];
                let score = match &packed {
                    Some(packed) => packed_index_score(packed, key, scale),
                    None => index_score(queries, key, scale),
                };
                *candidate = (index, score);
            }
        };
        if parallel && count > 0 {
            let candidates = SyncPtr(work.ranked.as_mut_ptr());
            let chunk = count.div_ceil(pool.threads());
            pool.run(count.div_ceil(chunk), &|task, _| {
                let start = task * chunk;
                let len = chunk.min(count - start);
                // SAFETY: each task owns a disjoint chunk, and run joins all tasks.
                let ranked =
                    unsafe { std::slice::from_raw_parts_mut(candidates.get().add(start), len) };
                score_range(start, ranked);
            });
        } else {
            score_range(0, &mut work.ranked);
        }
        if work.ranked.iter().any(|&(_, score)| !score.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite QSA score",
            ));
        }
        Ok(())
    }

    /// `attend` with the same arithmetic per head and in the same order (so
    /// the output bits are identical), but faster:
    /// - the `GROUP` query heads that share a KV head are SIMD lanes, so every
    ///   key/value row is read once per KV head instead of once per query head,
    ///   and each lane is still a plain sequential sum;
    /// - scores are independent per row, so rows are split across threads;
    /// - softmax runs per head; the value sum runs per (KV head, element slice),
    ///   rows in selection order, so every output element adds in the old order.
    fn attend_grouped(&self, pool: &Pool, work: &mut Scratch) -> io::Result<()> {
        const GROUP: usize = QUERY_HEADS / KV_HEADS;
        // 16-float slices give 32 value tasks (load balance over 10 threads);
        // every output element still sums its rows in selection order.
        const SLICE: usize = 16;
        const SLICES: usize = HEAD_WIDTH / SLICE;
        let scale = (HEAD_WIDTH as f32).sqrt().recip();
        let rows = work.selection.len();
        if rows == 0 {
            return self.attend(pool, work);
        }
        // queries[kv * HEAD_WIDTH + i][lane] = element i of query head kv * GROUP + lane.
        let mut queries = vec![[0.0f32; GROUP]; KV_HEADS * HEAD_WIDTH];
        for head in 0..QUERY_HEADS {
            let (kv, lane) = (head / GROUP, head % GROUP);
            let at = head * 2 * HEAD_WIDTH;
            for i in 0..HEAD_WIDTH {
                queries[kv * HEAD_WIDTH + i][lane] = work.query_gate[at + i];
            }
        }
        let selection = &work.selection;
        let keys = &self.keys;
        let values = &self.values;
        let failed = AtomicBool::new(false);
        // Round 8: software prefetch of the rows a few steps ahead. The rows
        // are a gather (selected pools), which the hardware prefetchers cannot
        // follow. NOVA_ATTN_PREFETCH=<rows ahead>, 0 = off.
        let ahead = attn_prefetch_distance();

        // 1. Scores, rows split across threads: logits[head * SELECTION_LIMIT + row].
        let scores = SyncPtr(work.logits.as_mut_ptr());
        let chunk = rows.div_ceil(pool.threads().max(1)).max(32);
        pool.run(rows.div_ceil(chunk), &|task, _| {
            let start = task * chunk;
            let end = (start + chunk).min(rows);
            for kv in 0..KV_HEADS {
                let lanes = &queries[kv * HEAD_WIDTH..(kv + 1) * HEAD_WIDTH];
                for (j, &row) in selection.iter().enumerate().take(end).skip(start) {
                    if ahead > 0 {
                        if let Some(&next) = selection.get(j + ahead) {
                            prefetch_floats(keys, next * KV_WIDTH + kv * HEAD_WIDTH, HEAD_WIDTH);
                        }
                    }
                    let at = row * KV_WIDTH + kv * HEAD_WIDTH;
                    let key = &keys[at..at + HEAD_WIDTH];
                    let mut acc = [-0.0f32; GROUP];
                    for (query, &k) in lanes.iter().zip(key) {
                        for lane in 0..GROUP {
                            acc[lane] += query[lane] * k;
                        }
                    }
                    for (lane, &sum) in acc.iter().enumerate() {
                        let score = sum * scale;
                        if !score.is_finite() {
                            failed.store(true, Ordering::Relaxed);
                        }
                        // SAFETY: each task owns rows start..end of every head.
                        unsafe { *scores.get().add((kv * GROUP + lane) * SELECTION_LIMIT + j) = score };
                    }
                }
            }
        });
        if failed.load(Ordering::Relaxed) {
            return Err(nonfinite_attention());
        }

        // 2. Softmax per head; logits become probabilities (score / mass).
        pool.run(QUERY_HEADS, &|head, _| {
            // SAFETY: each task owns one head's row range.
            let scores = unsafe {
                std::slice::from_raw_parts_mut(scores.get().add(head * SELECTION_LIMIT), rows)
            };
            let mut max = f32::NEG_INFINITY;
            for &score in scores.iter() {
                max = max.max(score);
            }
            let mut mass = 0.0;
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
                mass += *score;
            }
            for score in scores.iter_mut() {
                *score /= mass;
            }
        });

        // 3. Weighted values and the sigmoid gate, per (KV head, element slice).
        let probabilities = &work.logits;
        let query_gate = &work.query_gate;
        let output = SyncPtr(work.output.as_mut_ptr());
        pool.run(KV_HEADS * SLICES, &|task, _| {
            let (kv, first) = (task / SLICES, task % SLICES * SLICE);
            let mut acc = [[0.0f32; SLICE]; GROUP];
            for (j, &row) in selection.iter().enumerate() {
                if ahead > 0 {
                    if let Some(&next) = selection.get(j + ahead) {
                        prefetch_floats(values, next * KV_WIDTH + kv * HEAD_WIDTH + first, SLICE);
                    }
                }
                let at = row * KV_WIDTH + kv * HEAD_WIDTH + first;
                let value = &values[at..at + SLICE];
                for (lane, sums) in acc.iter_mut().enumerate() {
                    let probability = probabilities[(kv * GROUP + lane) * SELECTION_LIMIT + j];
                    for (y, &x) in sums.iter_mut().zip(value) {
                        *y += probability * x;
                    }
                }
            }
            for (lane, sums) in acc.iter().enumerate() {
                let head = kv * GROUP + lane;
                let gates = &query_gate[head * 2 * HEAD_WIDTH + HEAD_WIDTH + first..][..SLICE];
                for (e, (&sum, &gate)) in sums.iter().zip(gates).enumerate() {
                    // SAFETY: each task owns this slice of its heads' outputs.
                    unsafe { *output.get().add(head * HEAD_WIDTH + first + e) = sum * sigmoid(gate) };
                }
            }
        });
        Ok(())
    }

    fn attend(&self, pool: &Pool, work: &mut Scratch) -> io::Result<()> {
        let scale = (HEAD_WIDTH as f32).sqrt().recip();
        let parallel = work.parallel(pool) && work.selection.len() >= PARALLEL_ROWS;
        let selection = &work.selection;
        let query_gate = &work.query_gate;
        let attend_head = |head, output: &mut [f32], scores: &mut [f32]| {
            let at = head * (2 * HEAD_WIDTH);
            let (query, gate) = query_gate[at..at + 2 * HEAD_WIDTH].split_at(HEAD_WIDTH);
            self.attend_head(head, query, gate, selection, scale, scores, output)
        };
        if parallel {
            let output = SyncPtr(work.output.as_mut_ptr());
            let logits = SyncPtr(work.logits.as_mut_ptr());
            let failed = AtomicBool::new(false);
            pool.run(QUERY_HEADS, &|head, _| {
                // SAFETY: each task owns one head's output and score ranges.
                // Neither buffer can be resized until run has joined all tasks.
                let (output, scores) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            output.get().add(head * HEAD_WIDTH),
                            HEAD_WIDTH,
                        ),
                        std::slice::from_raw_parts_mut(
                            logits.get().add(head * SELECTION_LIMIT),
                            selection.len(),
                        ),
                    )
                };
                if attend_head(head, output, scores).is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            });
            if failed.load(Ordering::Relaxed) {
                return Err(nonfinite_attention());
            }
        } else {
            let scores = &mut work.logits[..selection.len()];
            for (head, output) in work.output.chunks_exact_mut(HEAD_WIDTH).enumerate() {
                attend_head(head, output, scores)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_head(
        &self,
        head: usize,
        query: &[f32],
        gate: &[f32],
        selection: &[usize],
        scale: f32,
        scores: &mut [f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        let kv_offset = (head / (QUERY_HEADS / KV_HEADS)) * HEAD_WIDTH;
        let mut max = f32::NEG_INFINITY;
        for (&row, score) in selection.iter().zip(&mut *scores) {
            let at = row * KV_WIDTH + kv_offset;
            *score = dot(query, &self.keys[at..at + HEAD_WIDTH]) * scale;
            if !score.is_finite() {
                return Err(nonfinite_attention());
            }
            max = max.max(*score);
        }
        let mut mass = 0.0;
        for score in &mut *scores {
            *score = (*score - max).exp();
            mass += *score;
        }
        output.fill(0.0);
        for (&row, &score) in selection.iter().zip(scores.iter()) {
            let at = row * KV_WIDTH + kv_offset;
            let probability = score / mass;
            let value = &self.values[at..at + HEAD_WIDTH];
            for (y, &x) in output.iter_mut().zip(value) {
                *y += probability * x;
            }
        }
        for (dst, &gate) in output.iter_mut().zip(gate) {
            *dst *= sigmoid(gate);
        }
        Ok(())
    }
}

fn attn_prefetch_distance() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("NOVA_ATTN_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
    })
}

/// Prefetch the cache lines of `buffer[at..at + len]` (no effect on results).
#[inline(always)]
fn prefetch_floats(buffer: &[f32], at: usize, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if at + len <= buffer.len() {
        let base = buffer.as_ptr().wrapping_add(at).cast::<i8>();
        let mut offset = 0;
        while offset < len * 4 {
            // SAFETY: a prefetch never faults; the range is inside the buffer.
            unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(base.wrapping_add(offset)) };
            offset += 64;
        }
    }
    let _ = (buffer, at, len);
}

fn index_score(queries: &[f32], key: &[f32], scale: f32) -> f32 {
    let mut score = 0.0;
    for query in queries.chunks_exact(INDEX_WIDTH) {
        let similarity = dot(query, key);
        if !similarity.is_finite() {
            return f32::NAN;
        }
        score += similarity.max(0.0) * scale;
    }
    score
}

fn pack_index_queries(queries: &[f32]) -> [[f32; INDEX_HEADS]; INDEX_WIDTH] {
    std::array::from_fn(|column| std::array::from_fn(|head| queries[head * INDEX_WIDTH + column]))
}

fn packed_index_score(queries: &[[f32; INDEX_HEADS]; INDEX_WIDTH], key: &[f32], scale: f32) -> f32 {
    // Independent lanes allow SIMD without changing addition order within a head.
    let mut similarities = [0.0; INDEX_HEADS];
    for (query, &value) in queries.iter().zip(key) {
        for (sum, &coefficient) in similarities.iter_mut().zip(query) {
            *sum += coefficient * value;
        }
    }
    let mut score = 0.0;
    for similarity in similarities {
        if !similarity.is_finite() {
            return f32::NAN;
        }
        score += similarity.max(0.0) * scale;
    }
    score
}

fn nonfinite_attention() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "non-finite attention score")
}

fn select_rows(ranked: &mut [(usize, f32)], tokens: usize, selected: &mut Vec<usize>) {
    // Break equal scores by chronological order, then visit the selected KV rows in that order.
    ranked.select_nth_unstable_by(TOP_POOLS, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let winners = &mut ranked[..TOP_POOLS];
    winners.sort_unstable_by_key(|pair| pair.0);
    for (pool, _) in winners {
        let start = *pool * POOL;
        selected.extend(start..start + POOL);
    }
    // The incomplete trailing pool is always visible outside the top-k budget.
    selected.extend(ranked.len() * POOL..tokens);
}

struct Rope([(f32, f32); ROPE_HALF]);

impl Rope {
    /// Interleaved multimodal RoPE (Qwen3-VL "IMRoPE", sections 11/11/10):
    /// frequency i uses axis h when i % 3 == 1, w when i % 3 == 2 (i < 30),
    /// else t. With all three positions equal this is exactly `at`.
    fn at3([t, h, w]: [u32; 3]) -> Self {
        if t == h && h == w {
            return Self::at(t as usize);
        }
        const H_LIMIT: usize = 3 * exp::ROPE_SECTIONS[1];
        const W_LIMIT: usize = 3 * exp::ROPE_SECTIONS[2];
        let ratio = exp::ROPE_BASE.powf(-2.0 / exp::ROPE_WIDTH as f32);
        let mut angles = [t as f32, h as f32, w as f32];
        Self(std::array::from_fn(|i| {
            let axis = if i % 3 == 1 && i < H_LIMIT {
                1
            } else if i % 3 == 2 && i < W_LIMIT {
                2
            } else {
                0
            };
            let (sin, cos) = angles[axis].sin_cos();
            for angle in &mut angles {
                *angle *= ratio;
            }
            (sin, cos)
        }))
    }

    fn at(position: usize) -> Self {
        // For text all three IMRoPE axes share the same position.
        let ratio = exp::ROPE_BASE.powf(-2.0 / exp::ROPE_WIDTH as f32);
        let mut angle = position as f32;
        Self(std::array::from_fn(|_| {
            let (sin, cos) = angle.sin_cos();
            angle *= ratio;
            (sin, cos)
        }))
    }

    fn apply(&self, head: &mut [f32]) {
        let (first, second) = head[..exp::ROPE_WIDTH].split_at_mut(ROPE_HALF);
        for ((x, y), &(sin, cos)) in first.iter_mut().zip(second).zip(&self.0) {
            let old = *x;
            *x = old * cos - *y * sin;
            *y = *y * cos + old * sin;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_fits_only_inside_the_cache() {
        let mut state = State::new();
        state.keys = vec![1.0; 8];
        state.values = vec![1.0; 8];
        state.pools = vec![1.0; 2];
        let mark = state.mark();
        assert!(state.fits(&mark));
        let mut bytes = Vec::new();
        mark.write(&mut bytes).unwrap();
        let back = Mark::read(&mut bytes.as_slice()).unwrap();
        assert!(state.fits(&back));
        state.restore(&Mark { keys: 4, values: 4, pools: 1, partial_sum: back.partial_sum });
        // The original mark now lies past the shortened cache.
        assert!(!state.fits(&back));
    }

    #[test]
    fn pool_selection_includes_tail_beyond_the_budget() {
        let mut pools: Vec<_> = (0..TOP_POOLS + 1).map(|p| (p, 1.0)).collect();
        pools[0].1 = 0.0;
        let tokens = pools.len() * POOL + POOL - 1;
        let mut selected = Vec::new();
        select_rows(&mut pools, tokens, &mut selected);
        assert_eq!(selected, (POOL..tokens).collect::<Vec<_>>());
    }

    #[test]
    fn rope_rotates_matching_halves_only() {
        let mut head = [0.0; HEAD_WIDTH];
        head[0] = 1.0;
        head[exp::ROPE_WIDTH] = 2.0;
        Rope::at(1).apply(&mut head);
        assert!((head[0] - 1.0_f32.cos()).abs() < 1e-6);
        let mut same = [0.0; HEAD_WIDTH];
        same[3] = 1.0;
        Rope::at3([7, 7, 7]).apply(&mut same);
        let mut text = [0.0; HEAD_WIDTH];
        text[3] = 1.0;
        Rope::at(7).apply(&mut text);
        assert_eq!(same, text);
        assert!((head[ROPE_HALF] - 1.0_f32.sin()).abs() < 1e-6);
        assert_eq!(head[exp::ROPE_WIDTH], 2.0);
    }

    #[test]
    fn attention_uses_the_matching_kv_group_and_sigmoid_gate() {
        let mut state = State::new();
        state.keys.resize(2 * KV_WIDTH, 0.0);
        for value in [2.0, 12.0, 6.0, 20.0] {
            state.values.resize(state.values.len() + HEAD_WIDTH, value);
        }
        let mut scratch = Scratch::with_parallel(false);
        scratch.selection.extend([0, 1]);
        state.attend(&Pool::new(1), &mut scratch).unwrap();
        let boundary = (QUERY_HEADS / KV_HEADS) * HEAD_WIDTH;
        assert!(scratch.output[..boundary].iter().all(|&x| x == 2.0));
        assert!(scratch.output[boundary..].iter().all(|&x| x == 8.0));
    }

    fn signal(index: usize) -> f32 {
        ((index.wrapping_mul(8191).wrapping_add(index / 127) % 257) as f32 - 128.0) / 256.0
    }

    fn synthetic_state(tokens: usize) -> (State, [f32; INDEX_HEADS * INDEX_WIDTH]) {
        let state = State {
            keys: (0..tokens * KV_WIDTH).map(signal).collect(),
            values: (0..tokens * KV_WIDTH).map(|i| signal(i + 641)).collect(),
            pools: (0..tokens / POOL * INDEX_WIDTH)
                .map(|i| signal(i + 47))
                .collect(),
            partial_sum: [0.0; INDEX_WIDTH],
        };
        (state, std::array::from_fn(|i| signal(i + 113)))
    }

    fn synthetic_step(
        state: &State,
        pool: &Pool,
        queries: &[f32],
        work: &mut Scratch,
    ) -> io::Result<()> {
        let tokens = state.keys.len() / KV_WIDTH;
        work.selection.clear();
        if tokens / POOL <= TOP_POOLS {
            work.selection.extend(0..tokens);
        } else {
            state.rank(pool, queries, work)?;
            select_rows(&mut work.ranked, tokens, &mut work.selection);
        }
        state.attend(pool, work)
    }

    #[test]
    fn parallel_attention_preserves_selection_and_output_bits() {
        let pool = Pool::new(4);
        let mut serial = Scratch::with_parallel(false);
        let mut parallel = Scratch::with_parallel(true);
        parallel.packed_qsa = true;
        for (i, dst) in serial.query_gate.iter_mut().enumerate() {
            *dst = signal(i + 97);
        }
        parallel.query_gate.copy_from_slice(&serial.query_gate);
        for tokens in [2, 511, 512, 2048, 2051, 2052, 8195] {
            let (mut state, queries) = synthetic_state(tokens);
            if tokens == 2052 {
                state.pools.fill(0.0);
            }
            synthetic_step(&state, &pool, &queries, &mut serial).unwrap();
            synthetic_step(&state, &pool, &queries, &mut parallel).unwrap();
            assert_eq!(serial.selection, parallel.selection, "tokens={tokens}");
            assert!(
                serial
                    .output
                    .iter()
                    .zip(&parallel.output)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "tokens={tokens}"
            );
        }
    }

    #[test]
    fn parallel_attention_reports_invalid_scores() {
        let pool = Pool::new(4);
        let (mut state, queries) = synthetic_state(2055);
        let mut work = Scratch::with_parallel(true);
        work.packed_qsa = true;
        state.pools[0] = f32::INFINITY;
        assert_eq!(
            synthetic_step(&state, &pool, &queries, &mut work)
                .unwrap_err()
                .to_string(),
            "non-finite QSA score"
        );
        state.pools[0] = 0.0;
        state.keys[(2055 - 1) * KV_WIDTH + HEAD_WIDTH] = f32::NAN;
        assert_eq!(
            synthetic_step(&state, &pool, &queries, &mut work)
                .unwrap_err()
                .to_string(),
            "non-finite attention score"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn selected_cuda_attention_matches_cpu_and_falls_back() {
        use super::super::cuda::{Backend, CudaOptions};

        let mut gpu = Backend::new_with_attention(CudaOptions::default(), 0, 8192, 8192, true)
            .expect("CUDA context");
        let tiny_budget = CudaOptions {
            weight_budget_bytes: 1024 * 1024,
            ..CudaOptions::default()
        };
        let mut fallback = Backend::new_with_attention(tiny_budget, 0, 8192, 8192, true)
            .expect("CUDA context with small budget");
        let pool = Pool::new(1);
        let mut work = Scratch::with_parallel(false);
        let mut result = vec![0.0; QUERY_HEADS * HEAD_WIDTH];
        for (i, dst) in work.query_gate.iter_mut().enumerate() {
            *dst = signal(i + 97) * 4.0;
        }
        for tokens in [512, 2051, 2052, 8195] {
            let (mut state, queries) = synthetic_state(tokens);
            synthetic_step(&state, &pool, &queries, &mut work).unwrap();
            assert!(gpu.try_attention(
                &state.keys,
                &state.values,
                &work.selection,
                &work.query_gate,
                &mut result
            ));
            for (&actual, &expected) in result.iter().zip(&work.output) {
                assert!(
                    (actual - expected).abs() <= 4e-6,
                    "context {tokens}: {actual} vs {expected}"
                );
            }
            assert!(!fallback.try_attention(
                &state.keys,
                &state.values,
                &work.selection,
                &work.query_gate,
                &mut result
            ));
            state.keys[work.selection[0] * KV_WIDTH] = f32::NAN;
            assert!(!gpu.try_attention(
                &state.keys,
                &state.values,
                &work.selection,
                &work.query_gate,
                &mut result
            ));
        }
        assert_eq!(gpu.stats().attention_gpu_calls, 4);
        assert_eq!(gpu.stats().attention_fallbacks, 4);
        assert_eq!(fallback.stats().attention_fallbacks, 4);
        assert_eq!(fallback.stats().attention_workspace_bytes, 0);
    }

    #[test]
    #[ignore = "timing probe, run with --release --ignored --nocapture"]
    fn synthetic_attention_latency() {
        use std::{hint::black_box, time::Instant};

        let pool = Pool::new(Pool::default_threads());
        for tokens in [512, 1024, 2048, 4096, 8195, 32771] {
            let (state, queries) = synthetic_state(tokens);
            let mut work = [Scratch::with_parallel(false), Scratch::with_parallel(true)];
            for mode in &mut work {
                mode.packed_qsa = true;
            }
            let mut samples = [Vec::new(), Vec::new()];
            for pass in 0..110 {
                for mode in [pass % 2, 1 - pass % 2] {
                    let scratch = &mut work[mode];
                    for (i, dst) in scratch.query_gate.iter_mut().enumerate() {
                        *dst = signal(i + 97);
                    }
                    let start = Instant::now();
                    synthetic_step(&state, &pool, &queries, scratch).unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    black_box(&scratch.output);
                    if pass >= 10 {
                        samples[mode].push(elapsed);
                    }
                }
            }
            for (mode, samples) in samples.iter_mut().enumerate() {
                samples.sort_unstable_by(f64::total_cmp);
                println!(
                    "threads={} context={tokens} parallel={mode} p50_ms={:.3} p95_ms={:.3}",
                    pool.threads(),
                    samples[49],
                    samples[94]
                );
            }
        }
    }

    #[test]
    fn packed_qsa_preserves_score_bits() {
        let (_, queries) = synthetic_state(0);
        let packed = pack_index_queries(&queries);
        let scale = (INDEX_WIDTH as f32).sqrt().recip();
        for row in 0..1024 {
            let key: [f32; INDEX_WIDTH] = std::array::from_fn(|i| signal(row * INDEX_WIDTH + i));
            let scalar = index_score(&queries, &key, scale);
            assert_eq!(
                packed_index_score(&packed, &key, scale).to_bits(),
                scalar.to_bits()
            );
        }
    }

    #[test]
    #[ignore = "timing probe, run with --release --ignored --nocapture"]
    fn synthetic_qsa_scoring_latency() {
        use std::{hint::black_box, time::Instant};

        let pool = Pool::new(Pool::default_threads());
        for context in [8192, 28000, 131072] {
            let mut state = State::new();
            state.pools = (0..context / POOL * INDEX_WIDTH).map(signal).collect();
            let queries: [f32; INDEX_HEADS * INDEX_WIDTH] =
                std::array::from_fn(|i| signal(i + 113));
            let mut work = [Scratch::with_parallel(true), Scratch::with_parallel(true)];
            work[1].packed_qsa = true;
            let mut samples = [Vec::new(), Vec::new()];
            for pass in 0..110 {
                for mode in [pass % 2, 1 - pass % 2] {
                    let start = Instant::now();
                    state.rank(&pool, &queries, &mut work[mode]).unwrap();
                    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                    black_box(&work[mode].ranked);
                    if pass >= 10 {
                        samples[mode].push(elapsed);
                    }
                }
            }
            for (mode, samples) in samples.iter_mut().enumerate() {
                samples.sort_unstable_by(f64::total_cmp);
                println!(
                    "threads={} context={context} packed={mode} p50_ms={:.3} p95_ms={:.3}",
                    pool.threads(),
                    samples[49],
                    samples[94]
                );
            }
        }
    }
}
