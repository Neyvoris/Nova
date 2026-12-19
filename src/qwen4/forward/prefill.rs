//! CPU mixer projections using the same weights across a bounded token tile.

mod grouped;
pub(super) use grouped::{vram_unavailable, ExpertTile};

use super::{reader::Reader, silu, Mixer, EPS, RANK, STREAMS, WIDE, WIDTH};
use crate::{
    ops::{rms_norm, sigmoid},
    pool::Pool,
};
use std::io;

pub(super) const BATCH: usize = 8;
pub(super) const GROUPED_BATCH: usize = 4096;

pub(super) struct Prepared<'a> {
    pub embedding: &'a [f32],
    pub hidden: &'a [f32],
    pub inject: [f32; STREAMS],
}

pub(super) struct Scratch {
    embeddings: Vec<[f32; WIDTH]>,
    hidden: Vec<[f32; WIDTH]>,
    inject: [[f32; STREAMS]; BATCH],
    gamma: Vec<f32>,
    normalized: Vec<f32>,
    columns: Vec<[f32; BATCH]>,
    down: Vec<[f32; BATCH]>,
    gates: Vec<[f32; BATCH]>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            embeddings: vec![[0.0; WIDTH]; BATCH],
            hidden: vec![[0.0; WIDTH]; BATCH],
            inject: [[0.0; STREAMS]; BATCH],
            gamma: vec![0.0; WIDE],
            normalized: vec![0.0; WIDTH],
            columns: vec![[0.0; BATCH]; WIDE],
            down: vec![[0.0; BATCH]; RANK + STREAMS],
            gates: vec![[0.0; BATCH]; WIDE],
        }
    }

    pub(super) fn prepare(
        &mut self,
        reader: &mut Reader<'_>,
        pool: &Pool,
        tokens: &[u32],
    ) -> io::Result<()> {
        debug_assert!((2..=BATCH).contains(&tokens.len()));
        // PLE is applied in block 1. The input of block 0 depends only on this token.
        let mixer = Mixer::for_block(reader, 0, "attn")?;
        self.begin(reader, &mixer)?;
        for (lane, &token) in tokens.iter().enumerate() {
            let embedding = &mut self.embeddings[lane];
            reader.embedding("token_embd.weight", u64::from(token), embedding)?;
            for (gamma, columns) in self
                .gamma
                .chunks_exact(WIDTH)
                .zip(self.columns.chunks_exact_mut(WIDTH))
            {
                rms_norm(embedding, gamma, EPS, &mut self.normalized)?;
                for (column, &value) in columns.iter_mut().zip(&self.normalized) {
                    column[lane] = value;
                }
            }
        }
        self.finish(reader, pool, &mixer, tokens.len())
    }

    fn mix_streams(
        &mut self,
        reader: &mut Reader<'_>,
        pool: &Pool,
        mixer: &Mixer<'_>,
        streams: &[Vec<f32>],
    ) -> io::Result<()> {
        self.begin(reader, mixer)?;
        for (lane, streams) in streams.iter().enumerate() {
            for ((stream, gamma), columns) in streams
                .chunks_exact(WIDTH)
                .zip(self.gamma.chunks_exact(WIDTH))
                .zip(self.columns.chunks_exact_mut(WIDTH))
            {
                rms_norm(stream, gamma, EPS, &mut self.normalized)?;
                for (column, &value) in columns.iter_mut().zip(&self.normalized) {
                    column[lane] = value;
                }
            }
        }
        self.finish(reader, pool, mixer, streams.len())
    }

    fn begin(&mut self, reader: &mut Reader<'_>, mixer: &Mixer<'_>) -> io::Result<()> {
        reader.values(mixer.norm, &mut self.gamma)?;
        self.columns.fill([0.0; BATCH]);
        Ok(())
    }

    fn finish(
        &mut self,
        reader: &mut Reader<'_>,
        pool: &Pool,
        mixer: &Mixer<'_>,
        lanes: usize,
    ) -> io::Result<()> {
        reader.project_prefill_float(pool, mixer.down, &self.columns, &mut self.down)?;
        for (lane, inject) in self.inject[..lanes].iter_mut().enumerate() {
            for (value, raw) in inject.iter_mut().zip(&self.down[RANK..]) {
                *value = super::mixer_injection(raw[lane]);
            }
        }
        for row in &mut self.down[..RANK] {
            for value in row {
                *value = silu(*value / STREAMS as f32);
            }
        }
        reader.project_prefill_float(pool, mixer.up, &self.down[..RANK], &mut self.gates)?;
        for (lane, hidden) in self.hidden[..lanes].iter_mut().enumerate() {
            hidden.fill(0.0);
            for (streams, gates) in self
                .columns
                .chunks_exact(WIDTH)
                .zip(self.gates.chunks_exact(WIDTH))
            {
                for ((value, stream), gate) in hidden.iter_mut().zip(streams).zip(gates) {
                    *value += stream[lane] * sigmoid(gate[lane]);
                }
            }
            for value in hidden {
                *value /= STREAMS as f32;
            }
        }
        Ok(())
    }

    pub(super) fn token(&self, lane: usize) -> Prepared<'_> {
        Prepared {
            embedding: &self.embeddings[lane],
            hidden: &self.hidden[lane],
            inject: self.inject[lane],
        }
    }
}

/// r10.5 VRAM fallback: which rung to try after a prompt tile ran out of
/// VRAM. The order keeps the math of the normal path as long as it can:
/// 1. `Relieve`: the same tile again after routed experts and the prompt
///    scratch went back to the driver (same kernels, same tile).
/// 2. `Smaller`: halve the tile, down to the minimum (the GPU tile kernels
///    compute every token's row on its own; see VRAM-FALLBACK.md).
/// 3. `Floor`: the minimum tile with the reserve lowered to its floor.
/// 4. `Cpu`: the rest of the prompt on the CPU prompt path (different
///    kernels, so rounding can differ), only when no DeltaNet state of the
///    sequence lives on the GPU yet.
/// 5. `Fail`: report the error (the request fails, the engine recovers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rung {
    Relieve,
    Smaller(usize),
    Floor,
    Cpu,
    Fail,
}

/// One tile's way down the ladder.
#[derive(Clone, Copy, Debug)]
pub(super) struct Attempt {
    pub tokens: usize,
    relieved: bool,
    pub floor: bool,
}

impl Attempt {
    pub(super) fn new(tokens: usize) -> Self {
        Self { tokens, relieved: false, floor: false }
    }
}

/// Tile size policy and counters of the VRAM fallback.
#[derive(Debug)]
pub(super) struct TileLadder {
    pub enabled: bool,
    max: usize,
    pub min: usize,
    /// Largest tile tried next; halved by `Smaller`, doubled back at the
    /// start of each prompt that follows a prompt without VRAM trouble.
    pub cap: usize,
    eventful: bool,
    pub counters: super::PrefillFallback,
}

impl TileLadder {
    pub(super) fn new(enabled: bool, max: usize, min: usize) -> Self {
        let min = min.clamp(2, max.max(2));
        Self {
            enabled,
            max,
            min,
            cap: max,
            eventful: false,
            counters: super::PrefillFallback { tile_cap: max, ..Default::default() },
        }
    }

    pub(super) fn from_env(max: usize) -> Self {
        let min = std::env::var("NOVA_PREFILL_MIN_TILE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256);
        let enabled = std::env::var("NOVA_PREFILL_FALLBACK").map_or(true, |v| v != "0");
        Self::new(enabled, max, min)
    }

    /// A new prompt: grow the cap back after a prompt that had no trouble.
    pub(super) fn begin_prompt(&mut self) {
        if !self.eventful {
            self.cap = (self.cap * 2).min(self.max);
        }
        self.eventful = false;
        self.counters.tile_cap = self.cap;
    }

    /// Tokens in the next tile.
    pub(super) fn tile_len(&self, batch: usize, rest: usize) -> usize {
        if self.enabled {
            rest.min(batch.min(self.cap))
        } else {
            rest.min(batch)
        }
    }

    /// The next rung after `attempt` failed. `can_shrink` is false when the
    /// failure was a preflight (tile size does not change the weights), and
    /// `cpu_ok` when the CPU prompt path can take over the sequence.
    pub(super) fn next(&mut self, attempt: &mut Attempt, can_shrink: bool, cpu_ok: bool) -> Rung {
        self.eventful = true;
        let rung = if !attempt.relieved {
            attempt.relieved = true;
            Rung::Relieve
        } else if can_shrink && attempt.tokens > self.min {
            attempt.tokens = (attempt.tokens / 2).max(self.min);
            self.cap = attempt.tokens;
            self.counters.halvings += 1;
            Rung::Smaller(attempt.tokens)
        } else if !attempt.floor {
            attempt.floor = true;
            self.counters.floor_tiles += 1;
            Rung::Floor
        } else if cpu_ok {
            self.counters.cpu_fallbacks += 1;
            Rung::Cpu
        } else {
            self.counters.failures += 1;
            Rung::Fail
        };
        if rung != Rung::Fail {
            self.counters.retries += 1;
        }
        self.counters.tile_cap = self.cap;
        if self.counters.smallest_tile == 0 || attempt.tokens < self.counters.smallest_tile {
            self.counters.smallest_tile = attempt.tokens;
        }
        rung
    }
}

#[cfg(test)]
mod ladder_tests {
    use super::*;

    #[test]
    fn ladder_relieves_then_halves_to_the_minimum_then_floor_then_cpu() {
        let mut ladder = TileLadder::new(true, 4096, 256);
        let mut attempt = Attempt::new(4096);
        let mut rungs = Vec::new();
        loop {
            let rung = ladder.next(&mut attempt, true, true);
            rungs.push(rung);
            if matches!(rung, Rung::Cpu | Rung::Fail) {
                break;
            }
        }
        assert_eq!(
            rungs,
            [
                Rung::Relieve,
                Rung::Smaller(2048),
                Rung::Smaller(1024),
                Rung::Smaller(512),
                Rung::Smaller(256),
                Rung::Floor,
                Rung::Cpu,
            ]
        );
        assert_eq!(ladder.cap, 256);
        assert_eq!(ladder.counters.smallest_tile, 256);
        assert_eq!(ladder.counters.cpu_fallbacks, 1);
        // The cap stays small for the rest of this prompt.
        assert_eq!(ladder.tile_len(4096, 10_000), 256);
        // A prompt without trouble after a troubled one keeps it; the one
        // after that starts doubling it back.
        ladder.begin_prompt();
        assert_eq!(ladder.cap, 256);
        ladder.begin_prompt();
        assert_eq!(ladder.cap, 512);
        for _ in 0..8 {
            ladder.begin_prompt();
        }
        assert_eq!(ladder.cap, 4096);
    }

    #[test]
    fn ladder_without_cpu_fails_and_preflight_never_shrinks() {
        let mut ladder = TileLadder::new(true, 4096, 128);
        let mut attempt = Attempt::new(1500);
        assert_eq!(ladder.next(&mut attempt, false, false), Rung::Relieve);
        assert_eq!(ladder.next(&mut attempt, false, false), Rung::Floor);
        assert_eq!(ladder.next(&mut attempt, false, false), Rung::Fail);
        assert_eq!(ladder.cap, 4096);
        assert_eq!(ladder.counters.failures, 1);
        // An odd tile halves to the minimum, not below it.
        let mut attempt = Attempt::new(300);
        ladder.next(&mut attempt, true, false);
        assert_eq!(ladder.next(&mut attempt, true, false), Rung::Smaller(150));
        assert_eq!(ladder.next(&mut attempt, true, false), Rung::Smaller(128));
        assert_eq!(ladder.next(&mut attempt, true, false), Rung::Floor);
    }

    #[test]
    fn disabled_ladder_keeps_the_batch() {
        let ladder = TileLadder::new(false, 4096, 256);
        assert_eq!(ladder.tile_len(4096, 9000), 4096);
        assert_eq!(ladder.tile_len(4096, 100), 100);
    }
}
