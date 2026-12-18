//! Low-overhead per-token decode telemetry (Round 7).
//!
//! `TokenMeter` is fed once per generated token. It keeps every token's
//! latency for percentiles and, when a token is slower than a threshold
//! (`NOVA_STALL_MS`, default 250 ms), prints one `stall` line to stderr with
//! what that token spent its time on: per-phase profile deltas, SSD misses and
//! bytes, blocking waits, page faults, working set, free RAM and parked slots.
//! The whole per-token cost is a few atomic loads plus one
//! GetProcessMemoryInfo call (~1-2 microseconds).

use crate::profile;
use std::time::Instant;

/// Process memory counters (Windows; zeros elsewhere).
#[derive(Clone, Copy, Default, Debug)]
pub struct ProcessMemory {
    /// Soft + hard page faults since the process started.
    pub page_faults: u64,
    pub working_set: u64,
    /// Private committed bytes.
    pub private_bytes: u64,
}

#[cfg(windows)]
pub fn process_memory() -> ProcessMemory {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_nonpaged: usize,
        quota_nonpaged: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, ..Default::default() };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0;
    if !ok {
        return ProcessMemory::default();
    }
    ProcessMemory {
        page_faults: c.page_fault_count as u64,
        working_set: c.working_set as u64,
        private_bytes: c.pagefile_usage as u64,
    }
}

#[cfg(not(windows))]
pub fn process_memory() -> ProcessMemory {
    ProcessMemory::default()
}

/// Free physical memory in bytes (Windows "available"), if known.
#[cfg(windows)]
pub fn available_memory() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut s = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.avail_phys)
}

#[cfg(not(windows))]
pub fn available_memory() -> Option<u64> {
    None
}

/// Run the engine above normal priority (NOVA_PRIORITY=normal keeps the
/// default). Decode is a chain of fork-join steps on ~10 threads: when other
/// programs keep every core busy, a worker preempted for a scheduler quantum
/// stalls the whole step, and decode fell to ~3.5 tok/s with 16 busy
/// processes (Round 7 repro). Above-normal threads win those cores back;
/// idle workers sleep after 2 ms, so an idle engine takes no CPU.
/// Returns the class that was set, if any.
pub fn raise_priority() -> Option<&'static str> {
    let wanted = std::env::var("NOVA_PRIORITY").unwrap_or_else(|_| "above".into());
    #[cfg(windows)]
    {
        const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x8000;
        const HIGH_PRIORITY_CLASS: u32 = 0x80;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetPriorityClass(process: *mut core::ffi::c_void, class: u32) -> i32;
        }
        let (class, name) = match wanted.as_str() {
            "above" => (ABOVE_NORMAL_PRIORITY_CLASS, "above_normal"),
            "high" => (HIGH_PRIORITY_CLASS, "high"),
            _ => return None,
        };
        if unsafe { SetPriorityClass(GetCurrentProcess(), class) } != 0 {
            return Some(name);
        }
    }
    let _ = wanted;
    None
}

/// Engine counters sampled around each token (filled by the caller from
/// `Forward::expert_stats` / `cuda_stats`).
#[derive(Clone, Copy, Default, Debug)]
pub struct EngineCounters {
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub expert_read_bytes: u64,
    pub prefetched: u64,
    pub prefetch_used: u64,
    pub blocking_waits: u64,
    pub promoted_prefetches: u64,
    pub parked_slots: u64,
    pub resident_experts: u64,
    pub gpu_complete_experts: u64,
}

struct Sample {
    at: Instant,
    profile: Vec<u64>,
    memory: ProcessMemory,
    engine: EngineCounters,
}

impl Sample {
    fn take(engine: EngineCounters) -> Self {
        Self {
            at: Instant::now(),
            profile: profile::raw().to_vec(),
            memory: process_memory(),
            engine,
        }
    }
}

pub struct TokenMeter {
    threshold_ms: f64,
    last: Option<Sample>,
    /// Milliseconds of each measured token.
    pub latencies: Vec<f32>,
    pub stalls: usize,
    /// Page faults across all measured tokens.
    pub page_faults: u64,
    started: Instant,
    label: String,
}

impl TokenMeter {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            threshold_ms: std::env::var("NOVA_STALL_MS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(250.0),
            last: None,
            latencies: Vec::new(),
            stalls: 0,
            page_faults: 0,
            started: Instant::now(),
            label: label.into(),
        }
    }

    /// Call right before the first measured token's work starts.
    pub fn start(&mut self, engine: EngineCounters) {
        self.started = Instant::now();
        self.last = Some(Sample::take(engine));
    }

    /// Call after each token's work. `context` is the token position.
    pub fn token(&mut self, engine: EngineCounters, context: usize) {
        let now = Sample::take(engine);
        let Some(prev) = self.last.replace(now) else {
            return;
        };
        let now = self.last.as_ref().expect("just set");
        let ms = now.at.duration_since(prev.at).as_secs_f64() * 1000.0;
        self.latencies.push(ms as f32);
        let faults = now.memory.page_faults.saturating_sub(prev.memory.page_faults);
        self.page_faults += faults;
        if ms < self.threshold_ms {
            return;
        }
        self.stalls += 1;
        let names = profile::names();
        let mut phases: Vec<(&str, f64)> = names
            .iter()
            .zip(now.profile.iter().zip(&prev.profile))
            .map(|(&name, (a, b))| (name, a.saturating_sub(*b) as f64 * 1e-6))
            .filter(|&(_, ms)| ms >= 1.0)
            .collect();
        phases.sort_by(|a, b| b.1.total_cmp(&a.1));
        let phases: Vec<String> = phases.iter().map(|(n, ms)| format!("{n}={ms:.1}")).collect();
        let e = |f: fn(&EngineCounters) -> u64| f(&now.engine).saturating_sub(f(&prev.engine));
        eprintln!(
            "stall {} ms={ms:.1} ctx={context} misses={} read_mb={:.1} blocking_waits={} promoted={} \
             page_faults={faults} ws_mb={} private_mb={} free_ram_mb={} parked_slots={} resident_experts={} \
             gpu_experts={} phases_ms[{}]",
            self.label,
            e(|c| c.expert_misses),
            e(|c| c.expert_read_bytes) as f64 / 1e6,
            e(|c| c.blocking_waits),
            e(|c| c.promoted_prefetches),
            now.memory.working_set >> 20,
            now.memory.private_bytes >> 20,
            available_memory().map_or(-1, |b| (b >> 20) as i64),
            now.engine.parked_slots,
            now.engine.resident_experts,
            now.engine.gpu_complete_experts,
            phases.join(" "),
        );
    }

    /// `p50=.. p90=.. p95=.. p99=.. max=.. mean=..` in ms, plus stall count.
    pub fn summary(&self) -> String {
        if self.latencies.is_empty() {
            return "p50_ms=NA p90_ms=NA p95_ms=NA p99_ms=NA max_ms=NA mean_ms=NA stalls=0 page_faults=0".into();
        }
        let mut sorted = self.latencies.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let pick = |p: f64| sorted[((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1];
        let mean = sorted.iter().map(|&v| v as f64).sum::<f64>() / sorted.len() as f64;
        format!(
            "p50_ms={:.1} p90_ms={:.1} p95_ms={:.1} p99_ms={:.1} max_ms={:.1} mean_ms={mean:.1} stalls={} page_faults={}",
            pick(0.50),
            pick(0.90),
            pick(0.95),
            pick(0.99),
            sorted[sorted.len() - 1],
            self.stalls,
            self.page_faults
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_follow_the_nearest_rank_rule() {
        let mut meter = TokenMeter::new("t");
        meter.latencies = (1..=100).map(|v| v as f32).collect();
        let s = meter.summary();
        assert!(s.contains("p50_ms=50.0"), "{s}");
        assert!(s.contains("p99_ms=99.0"), "{s}");
        assert!(s.contains("max_ms=100.0"), "{s}");
    }

    #[test]
    fn process_memory_reads_something_on_windows() {
        let m = process_memory();
        if cfg!(windows) {
            assert!(m.working_set > 0);
        }
    }
}
