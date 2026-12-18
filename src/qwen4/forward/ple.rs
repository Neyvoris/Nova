use super::{dot, exp, reader::Reader, silu, CausalConv, EPS, STREAMS, TAPS, WIDE, WIDTH};
use crate::ops::{rms_norm, rms_norm_in_place, sigmoid};
use std::io;

const ROW_WIDTH: usize = exp::PLE_WIDTH as usize;
const HEADS: usize = exp::PLE_HEAD_VOCAB_SIZES.len();
const PER_NGRAM: usize = HEADS / (exp::PLE_NGRAM - 1);
const PREVIOUS: usize = exp::PLE_NGRAM - 1;

pub(super) struct State {
    convolution: CausalConv,
    embedding: Vec<f32>,
    key: Vec<f32>,
    query: Vec<f32>,
    value: Vec<f32>,
    gated: Vec<f32>,
    activation: Vec<f32>,
    gamma: Vec<f32>,
    kernel: Vec<f32>,
}

impl State {
    pub(super) fn new() -> Self {
        Self {
            convolution: CausalConv::new(WIDE, exp::PLE_NGRAM),
            embedding: vec![0.0; HEADS * ROW_WIDTH],
            key: vec![0.0; WIDE],
            query: vec![0.0; WIDE],
            value: vec![0.0; WIDTH],
            gated: vec![0.0; WIDE],
            activation: vec![0.0; WIDE],
            gamma: vec![0.0; WIDE],
            kernel: vec![0.0; WIDE * TAPS],
        }
    }

    pub(super) fn reset(&mut self) {
        self.convolution.reset();
    }

    /// Round 9: the convolution row the next `apply` overwrites, for undoing
    /// a speculative token (`undo` in reverse order restores exactly).
    pub(super) fn checkpoint(&self) -> (usize, Vec<f32>) {
        self.convolution.checkpoint()
    }

    pub(super) fn undo(&mut self, saved: &(usize, Vec<f32>)) {
        self.convolution.undo(saved);
    }

    pub(super) fn save(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.convolution.save(out)
    }

    pub(super) fn load(&mut self, input: &mut dyn std::io::Read) -> std::io::Result<()> {
        self.convolution.load(input)
    }

    pub(super) fn apply(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        token: u32,
        previous: [u32; PREVIOUS],
        streams: &mut [f32],
    ) -> io::Result<()> {
        let rows = embedding_rows(token, previous);
        for (row, dst) in rows
            .into_iter()
            .zip(self.embedding.chunks_exact_mut(ROW_WIDTH))
        {
            rd.embedding(exp::PLE_TENSOR, row, dst)?;
        }
        self.apply_rows(rd, block, streams)
    }

    /// `apply` taking the rows from a prefetch batch when one is pending.
    pub(super) fn apply_prefetched(
        &mut self,
        rd: &mut Reader<'_>,
        prefetch: &mut RowPrefetch,
        block: u32,
        token: u32,
        previous: [u32; PREVIOUS],
        streams: &mut [f32],
    ) -> io::Result<()> {
        let t0 = std::time::Instant::now();
        let hit = prefetch.finish(&mut self.embedding)?;
        let t1 = std::time::Instant::now();
        let result = if hit {
            self.apply_rows(rd, block, streams)
        } else {
            self.apply(rd, block, token, previous, streams)
        };
        if prefetch.debug {
            prefetch.debug_ms[0] += (t1 - t0).as_secs_f64() * 1e3;
            prefetch.debug_ms[1] += t1.elapsed().as_secs_f64() * 1e3;
            prefetch.debug_calls += 1;
            prefetch.debug_hits += u64::from(hit);
            if prefetch.debug_calls % 500 == 0 {
                let n = prefetch.debug_calls as f64;
                eprintln!(
                    "ple prefetch: calls={} hits={} wait_ms={:.3} rest_ms={:.3}",
                    prefetch.debug_calls,
                    prefetch.debug_hits,
                    prefetch.debug_ms[0] / n,
                    prefetch.debug_ms[1] / n
                );
            }
        }
        result
    }

    /// Floats of one token's embedding rows.
    pub(super) const TOKEN_FLOATS: usize = HEADS * ROW_WIDTH;

    /// Embedding row indices for a token and its predecessors.
    pub(super) fn rows(token: u32, previous: [u32; PREVIOUS]) -> [u64; HEADS] {
        embedding_rows(token, previous)
    }

    /// `apply` with the token's embedding rows already decoded.
    pub(super) fn apply_embedded(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        embedding: &[f32],
        streams: &mut [f32],
    ) -> io::Result<()> {
        self.embedding.copy_from_slice(embedding);
        self.apply_rows(rd, block, streams)
    }

    /// `apply` with the key (8192) and value (2048) projections precomputed.
    pub(super) fn apply_projected(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        key: &[f32],
        value: &[f32],
        streams: &mut [f32],
    ) -> io::Result<()> {
        self.key.copy_from_slice(key);
        self.value.copy_from_slice(value);
        self.apply_projections(rd, block, streams)
    }

    fn apply_rows(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        streams: &mut [f32],
    ) -> io::Result<()> {
        rd.project_layer(block, "ple_key.weight", &self.embedding, &mut self.key)?;
        rd.project_layer(block, "ple_value.weight", &self.embedding, &mut self.value)?;
        self.apply_projections(rd, block, streams)
    }

    fn apply_projections(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        streams: &mut [f32],
    ) -> io::Result<()> {

        rd.layer_values(block, "ple_norm_key.weight", &mut self.gamma)?;
        for (key, gamma) in self
            .key
            .chunks_exact_mut(WIDTH)
            .zip(self.gamma.chunks_exact(WIDTH))
        {
            rms_norm_in_place(key, gamma, EPS)?;
        }
        rd.layer_values(block, "ple_norm_query.weight", &mut self.gamma)?;
        for ((stream, gamma), query) in streams
            .chunks_exact(WIDTH)
            .zip(self.gamma.chunks_exact(WIDTH))
            .zip(self.query.chunks_exact_mut(WIDTH))
        {
            rms_norm(stream, gamma, EPS, query)?;
        }

        rd.layer_values(block, "ple_norm_conv.weight", &mut self.gamma)?;
        for index in 0..STREAMS {
            let offset = index * WIDTH;
            let range = offset..offset + WIDTH;
            let score =
                dot(&self.key[range.clone()], &self.query[range.clone()]) / (WIDTH as f32).sqrt();
            let signed_root = if score == 0.0 {
                0.0
            } else {
                score.abs().max(EPS).sqrt().copysign(score)
            };
            let weight = sigmoid(signed_root);
            let gated = &mut self.gated[range.clone()];
            for (dst, &value) in gated.iter_mut().zip(&self.value) {
                *dst = value * weight;
            }
            rms_norm(
                gated,
                &self.gamma[range.clone()],
                EPS,
                &mut self.query[range],
            )?;
        }
        rd.layer_values(block, "ple_conv1d.weight", &mut self.kernel)?;
        self.convolution
            .apply(&self.query, &self.kernel, &mut self.activation);
        for ((hidden, &gated), &conv) in streams.iter_mut().zip(&self.gated).zip(&self.activation) {
            *hidden += gated + silu(conv);
        }
        Ok(())
    }
}

/// Reads one token's PLE embedding rows in the background while the blocks
/// before `PLE_LAYER` run. The rows depend only on the token ids, so the
/// result is byte-identical to the synchronous path. NOVA_PLE_PREFETCH=0
/// turns it off.
pub(super) struct RowPrefetch {
    jobs: Vec<std::sync::mpsc::Sender<(Vec<u64>, usize)>>,
    results: std::sync::mpsc::Receiver<(usize, io::Result<Vec<u8>>)>,
    pending: usize,
    stride: usize,
    per: usize,
    debug: bool,
    debug_ms: [f64; 2],
    debug_calls: u64,
    debug_hits: u64,
}

impl RowPrefetch {
    const THREADS: usize = 8;

    pub(super) fn new(path: std::path::PathBuf) -> Option<Self> {
        if std::env::var("NOVA_PLE_PREFETCH").is_ok_and(|value| value == "0") {
            return None;
        }
        let (done, results) = std::sync::mpsc::channel();
        let mut jobs = Vec::new();
        for worker in 0..Self::THREADS {
            let file = std::fs::File::open(&path).ok()?;
            let (tx, rx) = std::sync::mpsc::channel::<(Vec<u64>, usize)>();
            let done = done.clone();
            std::thread::Builder::new()
                .name(format!("nova-ple-{worker}"))
                .spawn(move || {
                    while let Ok((offsets, stride)) = rx.recv() {
                        let mut bytes = vec![0u8; offsets.len() * stride];
                        let result = offsets
                            .iter()
                            .zip(bytes.chunks_exact_mut(stride))
                            .try_for_each(|(&offset, dst)| read_at(&file, offset, dst))
                            .map(|()| bytes);
                        if done.send((worker, result)).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
            jobs.push(tx);
        }
        Some(Self {
            jobs,
            results,
            pending: 0,
            stride: 0,
            per: 0,
            debug: std::env::var("NOVA_PLE_DEBUG").is_ok_and(|value| value == "1"),
            debug_ms: [0.0; 2],
            debug_calls: 0,
            debug_hits: 0,
        })
    }

    /// Start reading the rows for `token`. Drops any unread earlier batch.
    pub(super) fn start(&mut self, rd: &Reader<'_>, token: u32, previous: [u32; PREVIOUS]) -> io::Result<()> {
        self.start_rows(rd, &embedding_rows(token, previous))
    }

    /// `start` for every lane of a verify pass; `finish` then fills
    /// `lanes * TOKEN_FLOATS` floats.
    pub(super) fn start_lanes(&mut self, rd: &Reader<'_>, tokens: &[u32], histories: &[[u32; PREVIOUS]]) -> io::Result<()> {
        let rows: Vec<u64> = tokens
            .iter()
            .zip(histories)
            .flat_map(|(&token, &previous)| embedding_rows(token, previous))
            .collect();
        self.start_rows(rd, &rows)
    }

    fn start_rows(&mut self, rd: &Reader<'_>, rows: &[u64]) -> io::Result<()> {
        self.drain();
        let (offsets, stride) = rd.embedding_offsets(exp::PLE_TENSOR, rows, ROW_WIDTH)?;
        self.stride = stride;
        self.per = offsets.len().div_ceil(self.jobs.len());
        for (job, chunk) in self.jobs.iter().zip(offsets.chunks(self.per)) {
            job.send((chunk.to_vec(), stride)).map_err(|_| io::Error::other("PLE prefetch worker stopped"))?;
            self.pending += 1;
        }
        Ok(())
    }

    fn drain(&mut self) {
        while self.pending > 0 {
            if self.results.recv().is_err() {
                break;
            }
            self.pending -= 1;
        }
    }

    /// Wait for the batch started by `start` and decode it into `out`.
    /// Returns false when no batch is pending.
    pub(super) fn finish(&mut self, out: &mut [f32]) -> io::Result<bool> {
        if self.pending == 0 {
            return Ok(false);
        }
        let mut first_error = None;
        while self.pending > 0 {
            let (worker, result) = self
                .results
                .recv()
                .map_err(|_| io::Error::other("PLE prefetch worker stopped"))?;
            self.pending -= 1;
            match result {
                Ok(bytes) => {
                    let base = worker * self.per * ROW_WIDTH;
                    for (index, row) in bytes.chunks_exact(self.stride).enumerate() {
                        let at = base + index * ROW_WIDTH;
                        crate::q8::decode(row, &mut out[at..at + ROW_WIDTH])?;
                    }
                }
                Err(error) => first_error = first_error.or(Some(error)),
            }
        }
        first_error.map_or(Ok(true), Err)
    }
}

fn read_at(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(file, buf, offset)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        offset += read as u64;
        buf = &mut buf[read..];
    }
    Ok(())
}

fn embedding_rows(token: u32, previous: [u32; PREVIOUS]) -> [u64; HEADS] {
    let mut hash = u64::from(token).wrapping_mul(exp::PLE_MULTIPLIERS[0]);
    let mut rows = [0; HEADS];
    let mut offset = 0;
    let mut reset = false;
    for (index, previous) in previous.into_iter().enumerate() {
        reset |= previous == exp::PLE_EOS;
        let historical = if reset { exp::PLE_EOS } else { previous };
        hash ^= u64::from(historical).wrapping_mul(exp::PLE_MULTIPLIERS[index + 1]);
        for (head, row) in rows[index * PER_NGRAM..(index + 1) * PER_NGRAM]
            .iter_mut()
            .enumerate()
        {
            let size = exp::PLE_HEAD_VOCAB_SIZES[index * PER_NGRAM + head];
            *row = offset + hash % size;
            offset += size;
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eos_cuts_earlier_tokens_without_cutting_the_current_token() {
        let eos = exp::PLE_EOS;
        assert_eq!(
            embedding_rows(42, [eos, 73]),
            embedding_rows(42, [eos, eos])
        );
        assert_ne!(
            embedding_rows(eos, [73, 42]),
            embedding_rows(eos, [eos, eos])
        );
        let mut offset = 0;
        for (row, size) in embedding_rows(43, [42, 41])
            .into_iter()
            .zip(exp::PLE_HEAD_VOCAB_SIZES)
        {
            assert!((offset..offset + size).contains(&row));
            offset += size;
        }
    }
}
