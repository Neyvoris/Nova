//! CPU mixer projections using the same weights across a bounded token tile.

mod grouped;
pub(super) use grouped::ExpertTile;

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
