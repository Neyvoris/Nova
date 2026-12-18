//! Cheap wall-clock accumulators for the decode hot path.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

#[derive(Clone, Copy)]
pub enum Phase {
    Mixer,
    Delta,
    Attention,
    Ple,
    Router,
    ExpertIo,
    ExpertCpu,
    ExpertGpuWait,
    Shared,
    Promote,
    Output,
    GpuMatvec,
    CpuMatvec,
    Values,
    AttentionRank,
    OutputRead,
    OutputCpu,
    PrefillMixer,
    FirstMixer,
    AttProj,
    AttSelect,
    AttAttend,
    AttOut,
    /// Blocking wait for SSD expert reads (exclusive: not inside ExpertCpu).
    ExpertWait,
    /// CUDA victim upload completion waits (exclusive).
    UploadWait,
}

const NAMES: [&str; 25] = [
    "mixer",
    "delta",
    "attention",
    "ple",
    "router",
    "expert_io",
    "expert_cpu",
    "expert_gpu_wait",
    "shared",
    "promote",
    "output",
    "gpu_matvec",
    "cpu_matvec",
    "values",
    "attention_rank",
    "output_read",
    "output_cpu",
    "prefill_mixer",
    "first_mixer",
    "att_proj",
    "att_select",
    "att_attend",
    "att_out",
    "expert_wait",
    "upload_wait",
];

static NANOS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

pub(crate) fn add(phase: Phase, since: Instant) {
    NANOS[phase as usize].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Add a measured duration (for exclusive timings computed by subtraction).
pub(crate) fn add_nanos(phase: Phase, nanos: u64) {
    NANOS[phase as usize].fetch_add(nanos, Ordering::Relaxed);
}

/// Raw nanosecond totals per phase, cheap enough to read every token
/// (per-token deltas for stall telemetry).
pub fn raw() -> [u64; NAMES.len()] {
    std::array::from_fn(|i| NANOS[i].load(Ordering::Relaxed))
}

/// Phase names in the order of `raw`.
pub fn names() -> &'static [&'static str] {
    &NAMES
}

/// Seconds spent in each phase since the last reset.
pub fn snapshot() -> Vec<(&'static str, f64)> {
    NAMES
        .iter()
        .zip(&NANOS)
        .map(|(&name, nanos)| (name, nanos.load(Ordering::Relaxed) as f64 * 1e-9))
        .collect()
}

static CALLS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

pub(crate) fn count(phase: Phase) {
    CALLS[phase as usize].fetch_add(1, Ordering::Relaxed);
}

/// Calls recorded with `count` since the last reset.
pub fn calls() -> Vec<(&'static str, u64)> {
    NAMES
        .iter()
        .zip(&CALLS)
        .map(|(&name, calls)| (name, calls.load(Ordering::Relaxed)))
        .filter(|&(_, n)| n > 0)
        .collect()
}

pub fn reset() {
    for nanos in NANOS.iter().chain(&CALLS) {
        nanos.store(0, Ordering::Relaxed);
    }
}
