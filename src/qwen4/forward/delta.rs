use super::{dot, exp, reader::Reader, silu, CausalConv, EPS, TAPS};
use crate::{
    ops::{rms_norm_in_place, sigmoid},
    pool::{Pool, SyncPtr},
};
use std::{
    io,
    sync::atomic::{AtomicBool, Ordering},
};

const KEY_HEADS: usize = exp::DELTA_KEY_HEADS;
const VALUE_HEADS: usize = exp::DELTA_VALUE_HEADS;
const HEAD_WIDTH: usize = exp::DELTA_HEAD_WIDTH;
const QK_WIDTH: usize = KEY_HEADS * HEAD_WIDTH;
const INNER: usize = VALUE_HEADS * HEAD_WIDTH;
const QKV: usize = 2 * QK_WIDTH + INNER;

pub(super) struct State {
    convolution: CausalConv,
    memory: Vec<f32>,
    /// Where this sequence's state lives, decided at its first token.
    backend: Backend,
    gpu_cursor: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Backend {
    Undecided,
    Cpu,
    Gpu,
}

pub(super) struct Scratch {
    qkv_gate: Vec<f32>,
    convolved: Vec<f32>,
    kernel: Vec<f32>,
    output: Vec<f32>,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            qkv_gate: vec![0.0; QKV + INNER],
            convolved: vec![0.0; QKV],
            kernel: vec![0.0; QKV * TAPS],
            output: vec![0.0; INNER],
        }
    }
}

impl State {
    pub(super) fn new() -> Self {
        Self {
            convolution: CausalConv::new(QKV, 1),
            memory: vec![0.0; VALUE_HEADS * HEAD_WIDTH * HEAD_WIDTH],
            backend: Backend::Undecided,
            gpu_cursor: 0,
        }
    }

    pub(super) fn save(&self, out: &mut dyn std::io::Write, rd: &mut Reader<'_>, block: u32) -> io::Result<()> {
        use super::snapshot::{put_bytes, put_f32s, put_u64};
        self.convolution.save(out)?;
        put_f32s(out, &self.memory)?;
        let backend = match self.backend {
            Backend::Undecided => 0,
            Backend::Cpu => 1,
            Backend::Gpu => 2,
        };
        put_u64(out, backend)?;
        put_u64(out, self.gpu_cursor as u64)?;
        if self.backend == Backend::Gpu {
            let Some(bytes) = rd.read_gpu_state(block)? else {
                return Err(super::snapshot::bad("GPU state missing"));
            };
            put_bytes(out, &bytes)?;
        }
        Ok(())
    }

    pub(super) fn load(&mut self, input: &mut dyn std::io::Read, rd: &mut Reader<'_>, block: u32) -> io::Result<()> {
        use super::snapshot::{bad, get_bytes, get_f32s, get_u64};
        self.convolution.load(input)?;
        let memory = get_f32s(input)?;
        if memory.len() != self.memory.len() {
            return Err(bad("delta memory shape"));
        }
        self.memory = memory;
        self.backend = match get_u64(input)? {
            0 => Backend::Undecided,
            1 => Backend::Cpu,
            2 => Backend::Gpu,
            _ => return Err(bad("delta backend")),
        };
        self.gpu_cursor = get_u64(input)? as usize;
        if self.backend == Backend::Gpu {
            let bytes = get_bytes(input)?;
            if !rd.write_gpu_state(block, &bytes)? {
                return Err(bad("GPU state cannot be restored"));
            }
        }
        Ok(())
    }

    /// Latency round: an in-memory checkpoint of this block's recurrent state.
    /// Like `save`, but the CPU memory matrix is written only when this
    /// sequence actually runs on the CPU (on the GPU it is unused), so a
    /// checkpoint is about 2 MiB per DeltaNet block instead of 4.
    pub(super) fn save_light(&self, out: &mut Vec<u8>, rd: &mut Reader<'_>, block: u32) -> io::Result<()> {
        use super::snapshot::{put_bytes, put_f32s, put_u64};
        self.convolution.save(out)?;
        let backend = match self.backend {
            Backend::Undecided => 0,
            Backend::Cpu => 1,
            Backend::Gpu => 2,
        };
        put_u64(out, backend)?;
        put_u64(out, self.gpu_cursor as u64)?;
        match self.backend {
            Backend::Cpu => put_f32s(out, &self.memory)?,
            Backend::Gpu => {
                let Some(bytes) = rd.read_gpu_state(block)? else {
                    return Err(super::snapshot::bad("GPU state missing"));
                };
                put_bytes(out, &bytes)?;
            }
            Backend::Undecided => {}
        }
        Ok(())
    }

    /// Restores a `save_light` checkpoint of the same sequence.
    pub(super) fn load_light(&mut self, input: &mut dyn std::io::Read, rd: &mut Reader<'_>, block: u32) -> io::Result<()> {
        use super::snapshot::{bad, get_bytes, get_f32s, get_u64};
        self.convolution.load(input)?;
        let backend = match get_u64(input)? {
            0 => Backend::Undecided,
            1 => Backend::Cpu,
            2 => Backend::Gpu,
            _ => return Err(bad("delta backend")),
        };
        self.gpu_cursor = get_u64(input)? as usize;
        match backend {
            Backend::Cpu => {
                let memory = get_f32s(input)?;
                if memory.len() != self.memory.len() {
                    return Err(bad("delta memory shape"));
                }
                self.memory = memory;
            }
            Backend::Gpu => {
                let bytes = get_bytes(input)?;
                if !rd.write_gpu_state(block, &bytes)? {
                    return Err(bad("GPU state cannot be restored"));
                }
            }
            Backend::Undecided => self.memory.fill(0.0),
        }
        self.backend = backend;
        Ok(())
    }

    pub(super) fn reset(&mut self) {
        self.memory.fill(0.0);
        self.convolution.reset();
        self.backend = Backend::Undecided;
        self.gpu_cursor = 0;
    }

    /// Run the attention-side mixer and this block on the GPU in one call.
    /// Returns false (nothing changed) when this sequence's state is on the CPU
    /// or the fused path is unavailable.
    pub(super) fn try_fused(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        streams: &[f32],
        output: &mut [f32],
        inject: &mut [f32],
    ) -> io::Result<bool> {
        if self.backend == Backend::Cpu
            || std::env::var_os("NOVA_CPU_DELTA").is_some()
            || std::env::var_os("NOVA_NO_FUSED_MIXER").is_some()
        {
            return Ok(false);
        }
        if !rd.mixer_delta_gpu(block, self.gpu_cursor, EPS, streams, output, inject)? {
            return Ok(false);
        }
        self.backend = Backend::Gpu;
        self.gpu_cursor = (self.gpu_cursor + 1) % (TAPS - 1);
        Ok(true)
    }

    /// Round 9: true when this sequence's state lives on the GPU (the only
    /// backend the speculative verify path checkpoints).
    pub(super) fn on_gpu(&self) -> bool {
        self.backend == Backend::Gpu
    }

    /// Round 9: GPU convolution-history cursor, saved and restored with the
    /// state snapshots of the verify path.
    pub(super) fn cursor(&self) -> usize {
        self.gpu_cursor
    }

    pub(super) fn set_cursor(&mut self, cursor: usize) {
        self.gpu_cursor = cursor;
    }

    /// Whether a prompt tile may run on the GPU (state not already on the CPU).
    pub(super) fn can_tile(&self) -> bool {
        self.backend != Backend::Cpu && std::env::var_os("NOVA_CPU_DELTA").is_none()
    }

    /// Attention mixer, this block for `tokens` consecutive tokens, the
    /// residual update of `streams` and the FFN mixer, all on the GPU.
    /// Returns false (nothing changed) when the GPU path is unavailable.
    pub(super) fn tile(
        &mut self,
        rd: &mut Reader<'_>,
        block: u32,
        tokens: usize,
        streams: &mut [f32],
        hidden: &mut [f32],
        inject: &mut [f32],
    ) -> io::Result<bool> {
        if !self.can_tile()
            || !rd.delta_tile_gpu(block, self.gpu_cursor, tokens, EPS, streams, hidden, inject, false)?
        {
            return Ok(false);
        }
        self.backend = Backend::Gpu;
        self.gpu_cursor = (self.gpu_cursor + tokens) % (TAPS - 1);
        Ok(true)
    }

    pub(super) fn apply(
        &mut self,
        rd: &mut Reader<'_>,
        pool: &Pool,
        block: u32,
        input: &[f32],
        output: &mut [f32],
        work: &mut Scratch,
    ) -> io::Result<()> {
        if self.backend != Backend::Cpu && std::env::var_os("NOVA_CPU_DELTA").is_none() {
            if rd.delta_gpu(block, self.gpu_cursor, EPS, input, output)? {
                self.backend = Backend::Gpu;
                self.gpu_cursor = (self.gpu_cursor + 1) % (TAPS - 1);
                return Ok(());
            }
            if self.backend == Backend::Gpu {
                return Err(io::Error::other("DeltaNet state is on a GPU that is no longer usable"));
            }
        }
        self.backend = Backend::Cpu;
        let mut beta_alpha = [0.0; 2 * VALUE_HEADS];
        let tensors = [
            rd.layer(block, "attn_qkv_gate.weight")?,
            rd.layer(block, "ssm_beta_alpha.weight")?,
        ];
        rd.project_fused(&tensors, input, &mut [&mut work.qkv_gate, &mut beta_alpha])?;
        let (qkv, gate) = work.qkv_gate.split_at(QKV);
        rd.layer_values(block, "ssm_conv1d.weight", &mut work.kernel)?;
        self.convolution
            .apply(qkv, &work.kernel, &mut work.convolved);
        for value in &mut work.convolved {
            *value = silu(*value);
        }

        let (beta, alpha) = beta_alpha.split_at(VALUE_HEADS);
        let mut bias = [0.0; VALUE_HEADS];
        let mut decay_scale = [0.0; VALUE_HEADS];
        let mut gamma = [0.0; HEAD_WIDTH];
        rd.layer_values(block, "ssm_dt.bias", &mut bias)?;
        rd.layer_values(block, "ssm_a", &mut decay_scale)?;
        rd.layer_values(block, "ssm_norm.weight", &mut gamma)?;

        // The GGUF stores Q, K, and V consecutively. Its V heads are reordered
        // so the K and Q head index is the V head index modulo KEY_HEADS.
        let (qk, values) = work.convolved.split_at_mut(2 * QK_WIDTH);
        let (queries, keys) = qk.split_at_mut(QK_WIDTH);
        for head in queries
            .chunks_exact_mut(HEAD_WIDTH)
            .chain(keys.chunks_exact_mut(HEAD_WIDTH))
        {
            let inv = (dot(head, head) + EPS).sqrt().recip();
            for value in head {
                *value *= inv;
            }
        }
        // Heads are independent: each task owns one head's memory and output.
        let memory = SyncPtr(self.memory.as_mut_ptr());
        let result = SyncPtr(work.output.as_mut_ptr());
        let (queries, keys, values) = (&*queries, &*keys, &*values);
        let failed = AtomicBool::new(false);
        pool.run(VALUE_HEADS, &|head, _| {
            let key_offset = (head % KEY_HEADS) * HEAD_WIDTH;
            let value_offset = head * HEAD_WIDTH;
            let q = &queries[key_offset..key_offset + HEAD_WIDTH];
            let k = &keys[key_offset..key_offset + HEAD_WIDTH];
            let v = &values[value_offset..value_offset + HEAD_WIDTH];
            // SAFETY: disjoint per-head ranges of the memory and output buffers.
            let (state, dst) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        memory.get().add(head * HEAD_WIDTH * HEAD_WIDTH),
                        HEAD_WIDTH * HEAD_WIDTH,
                    ),
                    std::slice::from_raw_parts_mut(result.get().add(value_offset), HEAD_WIDTH),
                )
            };
            let decay = (decay_scale[head] * softplus(alpha[head] + bias[head])).exp();
            update(state, q, k, v, decay, sigmoid(beta[head]), dst);
            if rms_norm_in_place(dst, &gamma, EPS).is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            for (value, &activation) in dst
                .iter_mut()
                .zip(&gate[value_offset..value_offset + HEAD_WIDTH])
            {
                *value *= sigmoid(activation);
            }
        });
        if failed.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid dimensions or non-finite math input",
            ));
        }
        rd.project_layer(block, "ssm_out.weight", &work.output, output)
    }
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn update(
    memory: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    output: &mut [f32],
) {
    let scale = (q.len() as f32).sqrt().recip();
    // Each contiguous row stores one output channel across the key dimension.
    for ((row, &value), dst) in memory.chunks_exact_mut(q.len()).zip(v).zip(output) {
        for weight in &mut *row {
            *weight *= decay;
        }
        let residual = beta * (value - dot(row, k));
        for (weight, &key) in row.iter_mut().zip(k) {
            *weight += residual * key;
        }
        *dst = dot(row, q) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_rule_decays_then_updates_and_reads() {
        let mut memory = [0.0; 4];
        let mut output = [0.0; 2];
        update(
            &mut memory,
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[4.0, 8.0],
            0.5,
            0.5,
            &mut output,
        );
        assert_eq!(memory, [2.0, 0.0, 4.0, 0.0]);
        update(
            &mut memory,
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[3.0, 0.0],
            0.5,
            0.5,
            &mut output,
        );
        assert_eq!(memory, [2.0, 0.0, 1.0, 0.0]);
        assert_eq!(
            output,
            [2.0 * 2.0_f32.sqrt().recip(), 2.0_f32.sqrt().recip()]
        );
    }
}
