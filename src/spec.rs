//! Round 9/10: exact speculative decoding support.
//!
//! * [`SuffixDrafter`]: prompt-lookup drafting. Every trigram and every
//!   8-gram of the token history (prompt + accepted output) is indexed by a
//!   rolling hash to its most recent end positions; a proposal continues the
//!   longest earlier occurrence of the current suffix, and a cursor keeps
//!   reading on from that source while the output follows it.
//! * [`Controller`]: picks how many drafted tokens to verify by expected
//!   committed tokens per millisecond, using step costs measured on this
//!   machine (single decode steps and verify passes of each width), and turns
//!   speculation off by itself whenever it does not pay.
//! * [`Drafter`]: the interface a draft source implements; DFlash 2 and MTP
//!   are declared here and report why they are unavailable (see
//!   [`dflash_status`], [`mtp_status`]).
//!
//! Drafts only decide which tokens the target model evaluates together. The
//! target model's own logits decide every emitted token (see
//! `examples/nova_serve.rs`): output is the same token sequence, with the same
//! sampler and RNG draws, as plain decoding.
//!
//! The drafter and the controller are adapted from Basalt
//! (https://github.com/jesdga95/basalt, `src/spec/suffix_drafter.cpp`,
//! `src/spec/controller.cpp`), MIT License, Copyright (c) 2026 Jesús Gulfo.
//! See THIRD_PARTY_NOTICES.md.

use std::collections::HashMap;

/// Most drafted tokens per verify pass (a pass holds K + 1 lanes).
pub const K_MAX: usize = 7;
/// Index ways per hash key (most recent end positions kept).
const WAYS: usize = 8;
/// Order of the long n-gram index.
const LONG_ORDER: usize = 8;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    pos: [u32; WAYS],
    n: u8,
}

impl Slot {
    fn push(&mut self, end: u32) {
        self.pos.copy_within(0..WAYS - 1, 1);
        self.pos[0] = end;
        if (self.n as usize) < WAYS {
            self.n += 1;
        }
    }
}

/// A draft source for speculative decoding.
pub trait Drafter {
    /// Up to `max_k` tokens expected to follow `history`, written to `out`.
    /// Returns the count and a confidence hint (lookup: match length).
    fn propose(&mut self, history: &[u32], max_k: usize, out: &mut Vec<u32>) -> (usize, usize);
    /// Short name for telemetry.
    fn name(&self) -> &'static str;
}

/// Prompt-lookup drafter (n-gram suffix matching over the history).
pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    hist: Vec<u32>,
    table: HashMap<u64, Slot>,
    long: HashMap<u64, Slot>,
    /// Position in `hist` the last proposal read from (0 = none).
    cursor_next: usize,
    last_match: usize,
}

impl SuffixDrafter {
    pub fn new(min_match: usize, max_match: usize) -> Self {
        let min_match = min_match.max(3);
        Self {
            min_match,
            max_match: max_match.max(min_match),
            hist: Vec::new(),
            table: HashMap::new(),
            long: HashMap::new(),
            cursor_next: 0,
            last_match: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hist.clear();
        self.table.clear();
        self.long.clear();
        self.cursor_next = 0;
        self.last_match = 0;
    }

    pub fn len(&self) -> usize {
        self.hist.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }

    /// Match length of the last proposal.
    pub fn last_match(&self) -> usize {
        self.last_match
    }

    /// Bring the index in line with `tokens`: extend it when it is a prefix,
    /// rebuild it otherwise.
    pub fn sync(&mut self, tokens: &[u32]) {
        let extend = self.hist.len() <= tokens.len() && tokens[..self.hist.len()] == self.hist[..];
        if !extend {
            self.reset();
        }
        self.cursor_next = 0;
        let have = self.hist.len();
        for &token in &tokens[have..] {
            self.append(token);
        }
    }

    fn key_at(&self, end: usize) -> u64 {
        let (a, b, c) = (self.hist[end - 2] as u64, self.hist[end - 1] as u64, self.hist[end] as u64);
        mix(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mix(b.wrapping_add(0x632B_E59B_D9B4_E019)) ^ (c << 1)) | 1
    }

    fn long_key_at(&self, end: usize) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..LONG_ORDER {
            h = mix(h ^ self.hist[end - i] as u64).wrapping_add(i as u64);
        }
        h | 1
    }

    /// Append one accepted token.
    pub fn append(&mut self, token: u32) {
        // The cursor follows its source while the output reproduces it.
        if self.cursor_next != 0 {
            if self.cursor_next < self.hist.len() && self.hist[self.cursor_next] == token {
                self.cursor_next += 1;
            } else {
                self.cursor_next = 0;
            }
        }
        self.hist.push(token);
        let end = self.hist.len() - 1;
        if end < 2 || end > u32::MAX as usize {
            return;
        }
        let key = self.key_at(end);
        self.table.entry(key).or_default().push(end as u32);
        if end + 1 >= LONG_ORDER {
            let key = self.long_key_at(end);
            self.long.entry(key).or_default().push(end as u32);
        }
    }

    /// Up to `max_k` tokens continuing the longest earlier occurrence of the
    /// current suffix (at least `min_match` tokens long).
    pub fn propose_tokens(&mut self, max_k: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        self.last_match = 0;
        let n = self.hist.len();
        if n < 4 || max_k == 0 {
            return 0;
        }
        let cur = n - 1;
        if self.cursor_next != 0 && self.cursor_next <= cur {
            let mut len = 0;
            while len < self.max_match
                && self.cursor_next > len
                && self.hist[self.cursor_next - 1 - len] == self.hist[cur - len]
            {
                len += 1;
            }
            if len >= self.min_match {
                self.last_match = len;
                out.extend(self.hist[self.cursor_next..=cur].iter().take(max_k));
                return out.len();
            }
            self.cursor_next = 0;
        }
        let slots = [
            (n >= LONG_ORDER).then(|| self.long.get(&self.long_key_at(cur))).flatten(),
            self.table.get(&self.key_at(cur)),
        ];
        let (mut best_end, mut best_len) = (0usize, 0usize);
        let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(2 * WAYS);
        for slot in slots.into_iter().flatten() {
            for &p in &slot.pos[..slot.n as usize] {
                let p = p as usize;
                if p >= cur || candidates.iter().any(|&(end, _)| end == p) {
                    continue;
                }
                let mut len = 0;
                while len < self.max_match && len <= p && self.hist[p - len] == self.hist[cur - len] {
                    len += 1;
                }
                candidates.push((p, len));
                if len > best_len {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if best_len < self.min_match {
            self.cursor_next = 0;
            return 0;
        }
        self.last_match = best_len;
        self.cursor_next = best_end + 1;
        // Round 10: other occurrences matching as long as the best one are
        // equally likely sources; draft only as far as they all agree, so an
        // ambiguous continuation does not pay for lanes that will be rejected.
        let mut limit = max_k;
        for &(end, len) in &candidates {
            if end == best_end || len < best_len {
                continue;
            }
            let agree = (1..=max_k)
                .take_while(|&j| {
                    let (a, b) = (best_end + j, end + j);
                    a <= cur && b <= cur && self.hist[a] == self.hist[b]
                })
                .count();
            limit = limit.min(agree.max(1));
        }
        out.extend(self.hist[best_end + 1..=cur].iter().take(limit));
        out.len()
    }
}

impl Drafter for SuffixDrafter {
    fn propose(&mut self, history: &[u32], max_k: usize, out: &mut Vec<u32>) -> (usize, usize) {
        if self.hist.len() > history.len() || history[..self.hist.len()] != self.hist[..] {
            self.sync(history);
        } else {
            for &token in &history[self.hist.len()..] {
                self.append(token);
            }
        }
        let count = self.propose_tokens(max_k, out);
        (count, self.last_match)
    }

    fn name(&self) -> &'static str {
        "lookup"
    }
}

/// DFlash 2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2): Round 10
/// implements it on the GPU (`Forward::dflash_load` / `dflash_draft`). This
/// checks only that the checkpoint is where the configuration says.
pub fn dflash_status(path: Option<&str>) -> Result<(), String> {
    let path = path.map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("NOVA_MODELS_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from("models")).join("Qwen4-35B-A3B-Dflash2").join("model.safetensors")
    });
    let file = if path.is_dir() { path.join("model.safetensors") } else { path };
    if file.exists() {
        Ok(())
    } else {
        Err(format!("DFlash 2 unavailable: checkpoint {} not found", file.display()))
    }
}

/// Native multi-token prediction. The loaded GGUF has no MTP / NextN tensors
/// (checked in Round 9: 882 tensors, blk.0-39 and the output head only).
pub fn mtp_status(has_mtp_tensors: bool) -> Result<(), String> {
    if has_mtp_tensors {
        Err("MTP tensors present, but the MTP head is not implemented in this build".into())
    } else {
        Err("MTP unavailable: the GGUF has no mtp/nextn tensors".into())
    }
}

/// Where a draft came from (separate statistics per source).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    #[default]
    Lookup,
    DFlash,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Lookup => "lookup",
            Source::DFlash => "dflash",
        }
    }
}

/// What the controller decided for one decode step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Choice {
    /// Drafted tokens to verify (0 = plain decode step).
    pub k: usize,
    pub expected_tokens: f64,
    pub tokens_per_ms: f64,
    pub source: Source,
    /// Taken while a source is on trial (to measure it), not yet proven.
    pub probe: bool,
    /// Confidence bucket of each DFlash draft.
    pub buckets: [u8; K_MAX],
    /// Predicted cost of the step per committed token (ms), drafting included.
    pub predicted_ms_per_token: f64,
}

/// Upper limits of the drafter-confidence buckets.
const CONFIDENCE: [f32; 7] = [0.3, 0.5, 0.7, 0.85, 0.95, 0.99, f32::INFINITY];

/// Acceptance rate with a prior and slow forgetting.
#[derive(Clone, Copy, Debug)]
struct Rate {
    hits: f64,
    total: f64,
}

impl Rate {
    const KEEP: f64 = 0.99;

    const fn prior(rate: f64) -> Self {
        Self { hits: rate * 2.0, total: 2.0 }
    }

    fn get(self) -> f64 {
        self.hits / self.total
    }

    /// Optimistic estimate for decisions: rarely tested buckets get a bonus
    /// (about half a standard error), so deeper draft positions are tried
    /// and learned instead of being cut forever by a pessimistic prior.
    fn optimistic(self) -> f64 {
        (self.get() + 0.5 / self.total.sqrt() * (self.get() * (1.0 - self.get())).sqrt().max(0.2)).min(0.98)
    }

    fn add(&mut self, hit: bool) {
        self.hits = self.hits * Self::KEEP + if hit { 1.0 } else { 0.0 };
        self.total = self.total * Self::KEEP + 1.0;
    }
}

/// Round 10.3: the economics of one draft source, judged on what it really
/// cost per committed token in this request.
#[derive(Clone, Debug)]
struct SourceState {
    on: bool,
    /// Last drafts of this request: (ms spent, tokens committed). A draft
    /// that was not verified is booked as its drafting time plus the plain
    /// step that followed it, for one token.
    window: std::collections::VecDeque<(f64, f64, f64)>,
    /// Plain tokens since the source was switched off, and how many to wait.
    idle: usize,
    wait: usize,
    /// Consecutive clearly losing trials (they lengthen the pause).
    failures: u32,
    /// Times it was switched off (all requests).
    pauses: u32,
    /// On/off changes (all requests).
    switches: u32,
}

impl SourceState {
    const WINDOW: usize = 24;
    /// Drafts in the window before a measured verdict.
    const JUDGE: usize = 8;
    /// Drafts before an early verdict on a clearly losing source.
    const EARLY: usize = 4;
    const WAIT_MIN: usize = 16;
    const WAIT_MAX: usize = 512;

    fn new() -> Self {
        Self {
            on: true,
            window: std::collections::VecDeque::with_capacity(Self::WINDOW + 1),
            idle: 0,
            wait: Self::WAIT_MIN,
            failures: 0,
            pauses: 0,
            switches: 0,
        }
    }

    /// Measured ms per committed token over the window (ratio of sums).
    fn cost(&self) -> Option<f64> {
        let (ms, tokens) = self.window.iter().fold((0.0, 0.0), |(a, b), &(m, t, _)| (a + m, b + t));
        (tokens > 0.0).then(|| ms / tokens)
    }

    /// Mean predicted ms per token of the drafts in the window.
    fn predicted(&self) -> Option<f64> {
        let n = self.window.len();
        (n > 0).then(|| self.window.iter().map(|w| w.2).sum::<f64>() / n as f64)
    }
}

/// Decision kinds kept for telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Decision {
    #[default]
    Plain,
    /// Plain step forced to measure the plain-decode cost.
    Calibrate,
    /// Drafted, then judged not worth verifying.
    Skip,
    Lookup,
    DFlash,
}

impl Decision {
    pub fn name(self) -> &'static str {
        match self {
            Decision::Plain => "plain",
            Decision::Calibrate => "calibrate",
            Decision::Skip => "skip",
            Decision::Lookup => "lookup",
            Decision::DFlash => "dflash",
        }
    }
}

/// Cost-aware speculation controller (Round 10.3).
///
/// Round 10.2 kept the plain-step cost as an EMA (rate 0.1) that started
/// from the first sample of the engine's life (a cold step right after the
/// warm-up prompt, ~300 ms), carried it into every later request and stopped
/// sampling plain steps once speculation ran (one in 64 passes). The estimate
/// therefore stayed near 100-160 ms against a real 40-60 ms, every verify
/// pass looked as cheap as a plain step, and DFlash never switched off in
/// chat. This version:
///
/// * Plain cost: median of recent plain steps, preferring this request's own
///   (at least three per request before any speculation, then one forced
///   plain step every `PLAIN_EVERY` committed tokens while speculating). One
///   cold or stalled step cannot move a median of three.
/// * Pass cost: per width, as a ratio to the plain cost measured at the same
///   time (shared scale on a prior curve plus a per-width correction).
/// * Acceptance: per lookup match length / per DFlash confidence bucket, with
///   a request-local calibration factor (observed / predicted acceptance), so
///   a change of task moves the predictions within a few passes.
/// * Verdict: each source keeps a window of its last drafts with their real
///   cost (drafting + verify + plain steps after unused drafts) and the
///   tokens they committed. It is switched off when that cost per token is
///   above the plain cost (+2% hysteresis), early when it is far above it,
///   and tried again after a pause (16..512 plain tokens, doubling only on
///   clear losses; a new request shortens it).
/// * The width of each pass maximises expected tokens per ms against the
///   plain step; the drafting time is sunk by then and only enters the
///   verdict.
pub struct Controller {
    k_max: usize,
    /// Committed tokens since the engine started, and request number.
    tokens: u64,
    request: u32,
    /// Recent plain steps: (token index, ms, request).
    plain: std::collections::VecDeque<(u64, f64, u32)>,
    plain_total: u64,
    plain_local: u32,
    /// Verify passes measured in this request.
    pass_local: u32,
    last_plain: u64,
    forced_plain: u64,
    /// Pass cost ratio to a plain step: prior curve x scale x per-width fix.
    scale: f64,
    width_fix: [f64; K_MAX + 2],
    pass_samples: [u64; K_MAX + 2],
    lookup_q: [[Rate; K_MAX]; 4],
    dflash_q: [Rate; CONFIDENCE.len()],
    /// Request-local acceptance calibration per source: (expected, accepted).
    calib: [(f64, f64); 2],
    /// Drafting time per source (ms, robust EMA).
    draft_ms: [f64; 2],
    src: [SourceState; 2],
    last_decision: Decision,
    last_reason: String,
    last_predicted: f64,
}

/// Pass cost of 1..=8 lanes relative to a plain step (measured 2026-12-17).
const PRIOR_RATIO: [f64; K_MAX + 1] = [1.0, 1.55, 2.0, 2.4, 2.8, 3.2, 3.55, 3.9];
/// Plain steps of a request needed before it speculates.
const PLAIN_LOCAL_MIN: u32 = 3;
/// While speculating, one plain step per this many committed tokens.
const PLAIN_EVERY: u64 = 48;
/// Plain samples kept, and the most recent ones the median is taken over
/// (a slow start, e.g. SSD stalls after a prompt, leaves the window fast).
const PLAIN_WINDOW: usize = 15;
const PLAIN_RECENT: usize = 5;
/// The last three plain samples of a request must agree within this factor
/// before it speculates (a cold start is still settling otherwise).
const PLAIN_STABLE: f64 = 1.35;
/// Plain samples older than this many tokens are dropped once newer ones exist.
const PLAIN_MAX_AGE: u64 = 1024;
/// A source is switched off above this multiple of the plain cost.
const OFF_MARGIN: f64 = 1.02;
/// ... or early (after `SourceState::EARLY` drafts) above this one.
const EARLY_FACTOR: f64 = 1.4;
/// A trial above this multiple counts as a clear loss (longer pause).
const LOSS_FACTOR: f64 = 1.15;
/// Prior plain cost before any measurement (never used to speculate).
const PLAIN_PRIOR_MS: f64 = 60.0;

impl Controller {
    pub fn new(k_max: usize) -> Self {
        Self {
            k_max: k_max.clamp(1, K_MAX),
            tokens: 0,
            request: 0,
            plain: std::collections::VecDeque::with_capacity(PLAIN_WINDOW + 1),
            plain_total: 0,
            plain_local: 0,
            pass_local: 0,
            last_plain: 0,
            forced_plain: 0,
            scale: 1.0,
            width_fix: [1.0; K_MAX + 2],
            pass_samples: [0; K_MAX + 2],
            lookup_q: [
                [Rate::prior(0.35); K_MAX],
                [Rate::prior(0.6); K_MAX],
                [Rate::prior(0.8); K_MAX],
                [Rate::prior(0.92); K_MAX],
            ],
            dflash_q: [0.15, 0.35, 0.5, 0.65, 0.8, 0.9, 0.96].map(Rate::prior),
            calib: [(2.0, 2.0); 2],
            draft_ms: [0.0; 2],
            src: [SourceState::new(), SourceState::new()],
            last_decision: Decision::Plain,
            last_reason: String::from("start"),
            last_predicted: 0.0,
        }
    }

    /// A new request: acceptance tables and pass-cost ratios carry over
    /// (properties of the drafter and the machine); the plain cost is
    /// measured again, every source is judged again on this request's own
    /// drafts, and a paused source gets an early retry.
    pub fn begin_request(&mut self) {
        self.request = self.request.wrapping_add(1);
        self.plain_local = 0;
        self.pass_local = 0;
        self.calib = [(2.0, 2.0); 2];
        for s in &mut self.src {
            s.window.clear();
            s.wait = s.wait.min(24);
        }
    }

    fn bucket(matched: usize) -> usize {
        if matched >= 16 {
            3
        } else if matched >= 8 {
            2
        } else if matched >= 5 {
            1
        } else {
            0
        }
    }

    fn confidence_bucket(p: f32) -> usize {
        CONFIDENCE.iter().position(|&limit| p < limit).unwrap_or(0)
    }

    pub fn k_max(&self) -> usize {
        self.k_max
    }

    /// Acceptance of the first draft of a lookup match of this length.
    pub fn acceptance(&self, matched: usize) -> f64 {
        self.lookup_q[Self::bucket(matched)][0].get()
    }

    /// Cost ratio of a pass of `lanes` lanes to a plain step.
    fn ratio(&self, lanes: usize) -> f64 {
        if lanes <= 1 {
            return 1.0;
        }
        let lanes = lanes.min(K_MAX + 1);
        (PRIOR_RATIO[lanes - 1] * self.scale * self.width_fix[lanes]).max(1.0)
    }

    /// Plain-step cost (ms): median of this request's plain steps once it has
    /// three, else together with the latest earlier ones.
    pub fn single(&self) -> f64 {
        let mut local: Vec<f64> =
            self.plain.iter().rev().filter(|s| s.2 == self.request).map(|s| s.1).take(PLAIN_RECENT).collect();
        if (local.len() as u32) < PLAIN_LOCAL_MIN {
            let need = 5usize.saturating_sub(local.len());
            local.extend(self.plain.iter().rev().filter(|s| s.2 != self.request).map(|s| s.1).take(need));
        }
        median(&mut local).unwrap_or(PLAIN_PRIOR_MS)
    }

    /// Plain samples available to the estimate, in this request.
    pub fn plain_local(&self) -> u32 {
        self.plain_local
    }

    /// Committed tokens since the last plain step.
    pub fn plain_age(&self) -> u64 {
        self.tokens.saturating_sub(self.last_plain)
    }

    /// The next step must be a plain one: the plain cost is not measured in
    /// this request yet, or its last sample is too old.
    pub fn needs_plain(&self) -> bool {
        self.plain_local < PLAIN_LOCAL_MIN || self.plain_age() >= PLAIN_EVERY || !self.plain_stable()
    }

    /// The last three plain samples of this request agree (bounded: after
    /// 12 local samples the estimate is used anyway).
    fn plain_stable(&self) -> bool {
        if self.plain_local >= 12 {
            return true;
        }
        let last: Vec<f64> =
            self.plain.iter().rev().filter(|s| s.2 == self.request).map(|s| s.1).take(3).collect();
        if last.len() < 3 {
            return false;
        }
        let (lo, hi) = last.iter().fold((f64::MAX, 0.0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        if hi > lo * PLAIN_STABLE {
            return false;
        }
        // Far slower than the earlier requests: probably a cold start (SSD
        // stalls after the prompt); keep measuring until it settles or the
        // request has shown it really is slower.
        let mut earlier: Vec<f64> =
            self.plain.iter().rev().filter(|s| s.2 != self.request).map(|s| s.1).take(PLAIN_RECENT).collect();
        match median(&mut earlier) {
            Some(before) if earlier.len() >= 3 => lo <= before * 1.5,
            _ => true,
        }
    }

    /// Record a plain decode step (one committed token).
    pub fn observe_single(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let speculating = self.src.iter().any(|s| s.on);
        if self.plain_local >= PLAIN_LOCAL_MIN && self.plain_age() >= PLAIN_EVERY && speculating {
            self.forced_plain += 1;
        }
        self.tokens += 1;
        self.plain.push_back((self.tokens, ms, self.request));
        while self.plain.len() > PLAIN_WINDOW
            || (self.plain.len() > 3
                && self.plain.front().is_some_and(|s| self.tokens - s.0 > PLAIN_MAX_AGE))
        {
            self.plain.pop_front();
        }
        self.plain_total += 1;
        self.plain_local += 1;
        self.last_plain = self.tokens;
        for i in 0..self.src.len() {
            let s = &mut self.src[i];
            if !s.on {
                s.idle += 1;
                if s.idle >= s.wait {
                    s.on = true;
                    s.window.clear();
                    s.switches += 1;
                    self.last_reason = format!("{}:retry_after_{}", Self::source_name(i), s.wait);
                }
            }
        }
    }

    fn source_name(i: usize) -> &'static str {
        if i == Source::DFlash as usize {
            "dflash"
        } else {
            "lookup"
        }
    }

    /// Record the drafting time of a source (DFlash runs a network).
    pub fn observe_draft(&mut self, source: Source, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let slot = &mut self.draft_ms[source as usize];
        *slot = if *slot == 0.0 { ms } else { *slot + 0.1 * (ms.min(3.0 * *slot) - *slot) };
    }

    /// Whether the DFlash network should run for the next token.
    pub fn wants_draft(&self) -> bool {
        !self.needs_plain() && self.src[Source::DFlash as usize].on
    }

    /// Whether prompt lookup may propose for the next token.
    pub fn wants_lookup(&self) -> bool {
        !self.needs_plain() && self.src[Source::Lookup as usize].on
    }

    fn rate(&self, source: Source, raw: f64) -> f64 {
        let (expected, got) = self.calib[source as usize];
        let factor = (got / expected.max(1e-9)).clamp(0.3, 1.5);
        (raw * factor).clamp(0.0, 0.98)
    }

    /// The width with the most expected tokens per ms (0 = plain). `probe`:
    /// the first drafts of a trial are always verified (at the best width
    /// above 0), so a trial measures real passes in this request instead of
    /// trusting cost ratios learned on another one.
    fn best(&self, source: Source, rates: &[f64], probe: bool) -> Choice {
        let single = self.single();
        let draft = if source == Source::DFlash { self.draft_ms[1] } else { 0.0 };
        let mut best = Choice {
            expected_tokens: 1.0,
            tokens_per_ms: 1.0 / single,
            source,
            predicted_ms_per_token: single,
            ..Choice::default()
        };
        let (mut expected, mut run) = (1.0, 1.0);
        let mut floor = if probe { 0.0 } else { best.tokens_per_ms };
        for (i, &rate) in rates.iter().enumerate().take(self.k_max) {
            run *= self.rate(source, rate);
            expected += run;
            let pass = single * self.ratio(i + 2);
            let per_ms = expected / pass;
            if per_ms > floor {
                floor = per_ms;
                best.k = i + 1;
                best.expected_tokens = expected;
                best.tokens_per_ms = per_ms;
                best.predicted_ms_per_token = (pass + draft) / expected;
            }
        }
        best
    }

    fn plain_choice(&mut self, decision: Decision) -> Choice {
        self.last_decision = decision;
        let single = self.single();
        Choice { expected_tokens: 1.0, tokens_per_ms: 1.0 / single, predicted_ms_per_token: single, ..Choice::default() }
    }

    /// How many of `available` looked-up tokens to verify.
    pub fn choose(&mut self, available: usize, matched: usize) -> Choice {
        if self.needs_plain() {
            return self.plain_choice(Decision::Calibrate);
        }
        if !self.src[Source::Lookup as usize].on {
            return self.plain_choice(Decision::Plain);
        }
        let rates = self.lookup_q[Self::bucket(matched)].map(Rate::optimistic);
        let probe = self.src[Source::Lookup as usize].window.len() < SourceState::EARLY;
        let mut best = self.best(Source::Lookup, &rates[..available.min(K_MAX)], probe);
        best.probe = probe;
        self.last_decision = if best.k > 0 { Decision::Lookup } else { Decision::Skip };
        self.last_predicted = best.predicted_ms_per_token;
        best
    }

    /// How many tokens of a DFlash draft to verify, from the drafter's own
    /// confidence in each.
    pub fn choose_dflash(&mut self, confidence: &[f32]) -> Choice {
        let mut buckets = [0u8; K_MAX];
        let mut rates = [0.0; K_MAX];
        for (i, &p) in confidence.iter().take(K_MAX).enumerate() {
            let bucket = Self::confidence_bucket(p);
            buckets[i] = bucket as u8;
            rates[i] = self.dflash_q[bucket].optimistic();
        }
        let probe = self.src[Source::DFlash as usize].window.len() < SourceState::EARLY;
        let mut best = self.best(Source::DFlash, &rates[..confidence.len().min(K_MAX)], probe);
        best.buckets = buckets;
        best.probe = probe;
        self.last_decision = if best.k > 0 { Decision::DFlash } else { Decision::Skip };
        self.last_predicted = best.predicted_ms_per_token;
        best
    }

    /// After a verify pass of `choice.k` drafts: `accepted` were accepted
    /// (a prefix); the pass took `ms` (verification only).
    pub fn observe(&mut self, choice: &Choice, accepted: usize, matched: usize, ms: f64) {
        if choice.k == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let lanes = (choice.k + 1).min(K_MAX + 1);
        let expected = self.ratio(lanes);
        // Only with a measured plain cost: a ratio to a guess teaches nothing.
        if self.plain_total >= u64::from(PLAIN_LOCAL_MIN) {
            let measured = (ms / self.single().max(0.001)).clamp(expected / 3.0, 3.0 * expected);
            let off = measured / expected;
            // Fast while this request has few passes (costs move with the
            // context and the expert cache), slower afterwards.
            let rate = if self.pass_local < 4 { 0.3 } else { 0.1 };
            self.pass_local += 1;
            self.scale = (self.scale * (1.0 + rate * (off - 1.0))).clamp(0.4, 3.0);
            self.width_fix[lanes] = (self.width_fix[lanes] * (1.0 + 0.05 * (off - 1.0))).clamp(0.6, 1.6);
            self.pass_samples[lanes] += 1;
        }
        // Positions 0..=accepted were tested (a rejection ends the run).
        let accepted = accepted.min(choice.k);
        let calib = &mut self.calib[choice.source as usize];
        for i in 0..choice.k.min(accepted + 1) {
            let hit = i < accepted;
            let raw = match choice.source {
                Source::Lookup => {
                    let q = &mut self.lookup_q[Self::bucket(matched)][i];
                    let raw = q.get();
                    q.add(hit);
                    raw
                }
                Source::DFlash => {
                    let q = &mut self.dflash_q[choice.buckets[i] as usize];
                    let raw = q.get();
                    q.add(hit);
                    raw
                }
            };
            calib.0 += raw;
            calib.1 += if hit { 1.0 } else { 0.0 };
        }
    }

    /// Book what a draft of `source` earned: `committed` tokens for `step_ms`
    /// of verification plus `draft_ms` of drafting. A draft that was not
    /// verified costs its drafting time (`committed` = 0, `step_ms` = 0); the
    /// plain step after it is booked with it.
    pub fn settle(&mut self, source: Source, committed: usize, step_ms: f64, draft_ms: f64) {
        self.settle_predicted(source, committed, step_ms, draft_ms, None);
    }

    /// `settle` with the prediction the choice was made on (ms per token,
    /// drafting included); None = the controller's last prediction.
    pub fn settle_predicted(
        &mut self,
        source: Source,
        committed: usize,
        step_ms: f64,
        draft_ms: f64,
        predicted: Option<f64>,
    ) {
        let single = self.single();
        let (ms, tokens) = if committed == 0 { (draft_ms + single, 1.0) } else { (step_ms + draft_ms, committed as f64) };
        let predicted = if committed == 0 { draft_ms + single } else { predicted.unwrap_or(self.last_predicted) };
        if committed > 0 {
            self.tokens += committed as u64;
        }
        let i = source as usize;
        let s = &mut self.src[i];
        if !s.on {
            return;
        }
        s.window.push_back((ms, tokens, predicted));
        while s.window.len() > SourceState::WINDOW {
            s.window.pop_front();
        }
        let Some(cost) = s.cost() else { return };
        let model = s.predicted().unwrap_or(cost);
        let n = s.window.len();
        // Accepted counts are noisy (1..k+1 per draft): a measured loss
        // switches the source off when the acceptance model agrees, or when
        // the loss is large or measured over the whole window.
        let window_tokens: f64 = s.window.iter().map(|w| w.1).sum();
        // Allowance for the noise of a short window (about one standard
        // error of the committed-token count).
        let allowance = OFF_MARGIN + 0.5 / window_tokens.max(1.0).sqrt();
        let verdict = if n >= SourceState::JUDGE && cost > single * allowance {
            Some("measured")
        } else if n >= SourceState::EARLY && cost > single * EARLY_FACTOR && model > single {
            Some("early")
        } else {
            None
        };
        if let Some(kind) = verdict {
            s.wait = if cost > single * LOSS_FACTOR {
                // A clear loss: exponential pause.
                s.failures = (s.failures + 1).min(6);
                (SourceState::WAIT_MIN << s.failures).min(SourceState::WAIT_MAX)
            } else {
                // A marginal one: the pause still grows, more slowly.
                (s.wait * 2).clamp(SourceState::WAIT_MIN, 128).max(SourceState::WAIT_MIN << s.failures)
            };
            s.on = false;
            s.idle = 0;
            s.pauses += 1;
            s.switches += 1;
            s.window.clear();
            self.last_reason = format!("{}:off_{kind}_{cost:.1}>{single:.1}", Self::source_name(i));
        } else if n >= SourceState::JUDGE && cost < single / OFF_MARGIN {
            s.failures = 0;
        }
    }

    /// Measured ms per committed token of a source in this request.
    pub fn measured(&self, source: Source) -> Option<f64> {
        self.src[source as usize].cost()
    }

    pub fn decision(&self) -> Decision {
        self.last_decision
    }

    /// Compact state for logs and request metrics (numbers and short words).
    pub fn summary(&self) -> String {
        let ratios: Vec<String> = (2..=self.k_max + 1)
            .map(|n| format!("{}{:.2}", if self.pass_samples[n] > 0 { "" } else { "~" }, self.ratio(n)))
            .collect();
        let dq: Vec<String> = self.dflash_q.iter().map(|q| format!("{:.2}", q.get())).collect();
        let lq: Vec<String> = self.lookup_q.iter().map(|row| format!("{:.2}", row[0].get())).collect();
        let single = self.single();
        let dflash = &self.src[Source::DFlash as usize];
        let lookup = &self.src[Source::Lookup as usize];
        let cost = |s: &SourceState| s.cost().map_or(String::from("-"), |c| format!("{c:.1}"));
        let speedup = |s: &SourceState| s.cost().map_or(0.0, |c| single / c.max(0.001));
        let calib = |i: usize| self.calib[i].1 / self.calib[i].0.max(1e-9);
        format!(
            "ctl_single_ms={single:.1} ctl_single_samples={} ctl_single_local={} ctl_single_age={} ctl_recal={} \
             ctl_pass_ratio={} ctl_lookup_q={} ctl_dflash_q={} ctl_dflash_draft_ms={:.1} ctl_probe_after={} \
             ctl_dflash_on={} ctl_dflash_gain={:.2} ctl_dflash_pauses={} ctl_dflash_cost_ms={} ctl_dflash_calib={:.2} \
             ctl_lookup_on={} ctl_lookup_gain={:.2} ctl_lookup_cost_ms={} ctl_switches={} ctl_pred_ms_tok={:.1} \
             ctl_decision={} ctl_reason={}",
            self.plain_total,
            self.plain_local,
            self.plain_age(),
            self.forced_plain,
            ratios.join(","),
            lq.join(","),
            dq.join(","),
            self.draft_ms[Source::DFlash as usize],
            dflash.wait,
            u8::from(dflash.on),
            speedup(dflash),
            dflash.pauses,
            cost(dflash),
            calib(Source::DFlash as usize),
            u8::from(lookup.on),
            speedup(lookup),
            cost(lookup),
            dflash.switches + lookup.switches,
            self.last_predicted,
            self.last_decision.name(),
            self.last_reason.replace(' ', "_"),
        )
    }
}

/// Lower median (robust to one outlier in three); None when empty.
fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[(values.len() - 1) / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafter_continues_a_repeated_stretch() {
        let mut d = SuffixDrafter::new(3, 64);
        let text: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4];
        let mut out = Vec::new();
        let (n, matched) = d.propose(&text, 4, &mut out);
        assert_eq!(n, 4);
        assert!(matched >= 4);
        assert_eq!(out, vec![5, 6, 7, 8]);
    }

    fn run(c: &mut Controller, steps: usize, confidence: &[f32], accept: usize, pass_ms: f64) -> (usize, usize) {
        let (mut drafts, mut passes) = (0, 0);
        for _ in 0..steps {
            if c.wants_draft() {
                drafts += 1;
                c.observe_draft(Source::DFlash, 15.0);
                let choice = c.choose_dflash(confidence);
                if choice.k > 0 {
                    passes += 1;
                    let accepted = accept.min(choice.k);
                    c.observe(&choice, accepted, 0, pass_ms);
                    c.settle(Source::DFlash, accepted + 1, pass_ms, 15.0);
                    continue;
                }
                c.settle(Source::DFlash, 0, 0.0, 15.0);
            }
            c.observe_single(60.0);
        }
        (drafts, passes)
    }

    #[test]
    fn controller_measures_plain_steps_first() {
        let mut c = Controller::new(7);
        assert!(!c.wants_draft());
        c.observe_single(60.0);
        c.observe_single(60.0);
        assert!(!c.wants_draft(), "three plain samples per request");
        c.observe_single(60.0);
        assert!(c.wants_draft());
        c.begin_request();
        assert!(!c.wants_draft(), "a new request measures the plain cost again");
    }

    #[test]
    fn controller_pauses_a_losing_drafter_and_tries_again() {
        let mut c = Controller::new(7);
        let (drafts, _) = run(&mut c, 1000, &[0.9; 7], 0, 150.0);
        assert!(drafts >= 12, "tried again after a pause: {drafts}");
        assert!(drafts < 120, "mostly paused: {drafts}");
        c.begin_request();
        assert!(c.src[Source::DFlash as usize].wait <= 24);
    }

    #[test]
    fn controller_keeps_a_winning_drafter_on() {
        let mut c = Controller::new(7);
        let (drafts, passes) = run(&mut c, 500, &[0.97; 7], 7, 200.0);
        assert!(drafts > 400 && passes > 400, "{drafts} {passes}");
    }

    #[test]
    fn controller_cuts_a_draft_where_confidence_drops() {
        let mut c = Controller::new(7);
        for _ in 0..3 {
            c.observe_single(60.0);
        }
        // Past the first drafts of the trial (those are always verified).
        for _ in 0..SourceState::EARLY {
            c.settle(Source::DFlash, 4, 120.0, 10.0);
        }
        assert_eq!(c.choose_dflash(&[0.999, 0.999, 0.999, 0.1, 0.999, 0.999, 0.999]).k, 3);
        assert_eq!(c.choose_dflash(&[0.1, 0.999, 0.999]).k, 0);
    }

    #[test]
    fn controller_falls_back_when_lookup_acceptance_is_low() {
        let mut c = Controller::new(4);
        for _ in 0..3 {
            c.observe_single(50.0);
        }
        for _ in 0..50 {
            let choice = Choice { k: 2, ..Choice::default() };
            c.observe(&choice, 0, 3, 90.0);
            c.settle(Source::Lookup, 1, 90.0, 0.0);
        }
        assert_eq!(c.choose(4, 3).k, 0);
    }

    /// The 2026-12-17 failure: a cold first step must not set the plain cost.
    #[test]
    fn cold_first_step_does_not_inflate_the_plain_cost() {
        let mut c = Controller::new(7);
        c.observe_single(316.0);
        c.observe_single(55.0);
        c.observe_single(57.0);
        assert!((c.single() - 57.0).abs() < 1e-9, "{}", c.single());
        c.begin_request();
        // Before the new request's own samples, earlier ones (median) stand in.
        assert!(c.single() < 80.0, "{}", c.single());
    }

    // ------------------------------------------------------------------
    // Synthetic scenarios (Round 10.3). They exercise the controller logic
    // with costs taken from the 2026-12-17 benchmark (1217-232510); they
    // say nothing about real model speed.

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// One synthetic workload segment.
    #[derive(Clone, Copy)]
    struct Segment {
        tokens: usize,
        /// Plain step cost at the segment start and end (ms, linear).
        plain: (f64, f64),
        /// Extra cost of the first `cold` plain steps (SSD stall), ms.
        cold: (usize, f64),
        /// Acceptance probability per draft position.
        accept: [f64; K_MAX],
        /// Verify pass cost ratio to the plain step by lanes (index = lanes).
        ratio: [f64; K_MAX + 2],
        /// Fixed pass cost (ms) instead of a ratio, when > 0.
        pass_fixed: f64,
        draft_ms: f64,
    }

    const CODE_RATIO: [f64; K_MAX + 2] = [1.0, 1.0, 1.55, 2.0, 2.3, 2.6, 2.9, 3.2, 3.5];
    const CHAT_RATIO: [f64; K_MAX + 2] = [1.0, 1.0, 1.6, 2.0, 2.3, 2.45, 2.75, 3.05, 3.35];

    fn code(tokens: usize) -> Segment {
        Segment {
            tokens,
            plain: (58.0, 58.0),
            cold: (0, 0.0),
            accept: [0.87, 0.72, 0.72, 0.76, 0.4, 0.4, 0.4],
            ratio: CODE_RATIO,
            pass_fixed: 0.0,
            draft_ms: 19.5,
        }
    }

    fn chat(tokens: usize) -> Segment {
        Segment {
            tokens,
            plain: (45.0, 45.0),
            cold: (0, 0.0),
            accept: [0.50, 0.44, 0.40, 0.55, 0.3, 0.3, 0.3],
            ratio: CHAT_RATIO,
            pass_fixed: 0.0,
            draft_ms: 19.5,
        }
    }

    #[derive(Debug, Default, Clone, Copy)]
    struct Outcome {
        tok_s: f64,
        coverage: f64,
        switches: u32,
        single_end: f64,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Policy {
        Off,
        Always(usize),
        Controller,
    }

    /// Runs segments as consecutive requests. Drafter confidence is the true
    /// acceptance with noise, so the buckets have something to learn.
    fn simulate(segments: &[Segment], policy: Policy, seed: u64) -> Vec<Outcome> {
        let mut c = Controller::new(7);
        let mut rng = Rng(seed | 1);
        let mut out = Vec::new();
        for seg in segments {
            c.begin_request();
            let (mut ms, mut tokens, mut covered, mut plain_steps) = (0.0, 0usize, 0usize, 0usize);
            let switches0 = c.src.iter().map(|s| s.switches).sum::<u32>();
            while tokens < seg.tokens {
                let t = tokens as f64 / seg.tokens as f64;
                let plain = seg.plain.0 + (seg.plain.1 - seg.plain.0) * t;
                let noise = 1.0 + 0.08 * (rng.f() - 0.5);
                let plain_now =
                    plain * noise + if plain_steps < seg.cold.0 { seg.cold.1 } else { 0.0 };
                let draft_now = matches!(policy, Policy::Always(_)) || (policy == Policy::Controller && c.wants_draft());
                if draft_now {
                    let draft = seg.draft_ms * (1.0 + 0.1 * (rng.f() - 0.5));
                    ms += draft;
                    c.observe_draft(Source::DFlash, draft);
                    let conf: Vec<f32> =
                        seg.accept.iter().map(|&a| (a + 0.25 * (rng.f() - 0.5)).clamp(0.01, 0.999) as f32).collect();
                    let choice = match policy {
                        Policy::Always(k) => Choice { k, source: Source::DFlash, ..Choice::default() },
                        _ => c.choose_dflash(&conf),
                    };
                    if choice.k > 0 {
                        let lanes = choice.k + 1;
                        let pass = if seg.pass_fixed > 0.0 { seg.pass_fixed } else { plain * seg.ratio[lanes] }
                            * (1.0 + 0.08 * (rng.f() - 0.5));
                        let mut accepted = 0;
                        while accepted < choice.k && rng.f() < seg.accept[accepted] {
                            accepted += 1;
                        }
                        ms += pass;
                        let committed = (accepted + 1).min(seg.tokens - tokens);
                        tokens += committed;
                        covered += committed;
                        if policy == Policy::Controller {
                            c.observe(&choice, accepted, 0, pass);
                            c.settle(Source::DFlash, accepted + 1, pass, draft);
                        }
                        continue;
                    }
                    if policy == Policy::Controller {
                        c.settle(Source::DFlash, 0, 0.0, draft);
                    }
                }
                ms += plain_now;
                tokens += 1;
                plain_steps += 1;
                c.observe_single(plain_now);
            }
            out.push(Outcome {
                tok_s: tokens as f64 * 1000.0 / ms,
                coverage: covered as f64 / tokens as f64,
                switches: c.src.iter().map(|s| s.switches).sum::<u32>() - switches0,
                single_end: c.single(),
            });
        }
        out
    }

    fn report(name: &str, segments: &[Segment]) -> (Vec<Outcome>, Vec<Outcome>, Vec<Outcome>) {
        let mean = |runs: Vec<Vec<Outcome>>| -> Vec<Outcome> {
            let n = runs.len() as f64;
            (0..runs[0].len())
                .map(|i| Outcome {
                    tok_s: runs.iter().map(|r| r[i].tok_s).sum::<f64>() / n,
                    coverage: runs.iter().map(|r| r[i].coverage).sum::<f64>() / n,
                    switches: runs.iter().map(|r| r[i].switches).max().unwrap_or(0),
                    single_end: runs.iter().map(|r| r[i].single_end).sum::<f64>() / n,
                })
                .collect()
        };
        let seeds = [11u64, 23, 37, 41, 53, 67, 79, 97];
        let off = mean(seeds.iter().map(|&s| simulate(segments, Policy::Off, s)).collect());
        let always = mean(seeds.iter().map(|&s| simulate(segments, Policy::Always(4), s)).collect());
        let ctl = mean(seeds.iter().map(|&s| simulate(segments, Policy::Controller, s)).collect());
        for i in 0..segments.len() {
            eprintln!(
                "SIM {name} seg{i}: off {:.2} | always-k4 {:.2} | controller {:.2} tok/s (coverage {:.0}%, switches {}, plain est {:.1} ms)",
                off[i].tok_s,
                always[i].tok_s,
                ctl[i].tok_s,
                ctl[i].coverage * 100.0,
                ctl[i].switches,
                ctl[i].single_end
            );
        }
        (off, always, ctl)
    }

    #[test]
    fn scenario_a_profitable_dflash_stays_on() {
        let (off, always, ctl) = report("A", &[code(512)]);
        assert!(always[0].tok_s > off[0].tok_s * 1.05, "scenario itself must favour DFlash");
        assert!(ctl[0].tok_s > off[0].tok_s * 1.05, "{:?} vs off {:?}", ctl[0], off[0]);
        assert!(ctl[0].coverage > 0.7, "{:?}", ctl[0]);
    }

    #[test]
    fn scenario_b_low_acceptance_falls_back_to_plain() {
        let (off, always, ctl) = report("B", &[chat(512)]);
        assert!(always[0].tok_s < off[0].tok_s * 0.85, "scenario itself must punish DFlash");
        assert!(ctl[0].tok_s > off[0].tok_s * 0.95, "{:?} vs off {:?}", ctl[0], off[0]);
        assert!(ctl[0].switches <= 12, "{:?}", ctl[0]);
    }

    #[test]
    fn scenario_c_task_changes_rust_chat_cpp() {
        let mut cpp = code(512);
        cpp.plain = (52.0, 52.0);
        cpp.accept = [0.85, 0.78, 0.72, 0.70, 0.4, 0.4, 0.4];
        let (off, _, ctl) = report("C", &[code(512), chat(512), cpp, chat(512)]);
        assert!(ctl[0].tok_s > off[0].tok_s * 1.05, "rust {:?}", ctl[0]);
        assert!(ctl[1].tok_s > off[1].tok_s * 0.95, "chat {:?}", ctl[1]);
        assert!(ctl[2].tok_s > off[2].tok_s * 1.03, "c++ {:?}", ctl[2]);
        assert!(ctl[3].tok_s > off[3].tok_s * 0.95, "chat again {:?}", ctl[3]);
    }

    #[test]
    fn scenario_d_initial_ssd_stall() {
        let mut stalled_chat = chat(512);
        stalled_chat.cold = (6, 260.0);
        let mut stalled_code = code(512);
        stalled_code.cold = (6, 260.0);
        let (off, _, ctl) = report("D", &[stalled_code, stalled_chat]);
        assert!(ctl[1].single_end < 52.0, "plain estimate recovered: {:?}", ctl[1]);
        assert!(ctl[1].tok_s > off[1].tok_s * 0.95, "chat {:?}", ctl[1]);
        assert!(ctl[0].tok_s > off[0].tok_s * 1.0, "code {:?}", ctl[0]);
    }

    #[test]
    fn scenario_e_plain_decode_speeds_up_as_the_cache_fills() {
        // A verify pass costs a fixed 140 ms (CPU-bound), plain steps get
        // faster from 75 to 38 ms: DFlash pays early and loses late.
        let mut seg = code(2000);
        seg.plain = (75.0, 38.0);
        seg.pass_fixed = 140.0;
        seg.accept = [0.85, 0.75, 0.7, 0.7, 0.4, 0.4, 0.4];
        let early = Segment { tokens: 700, plain: (75.0, 62.0), ..seg };
        let late = Segment { tokens: 700, plain: (45.0, 38.0), ..seg };
        let (off, always, ctl) = report("E", &[seg, early, late]);
        let best = |i: usize| off[i].tok_s.max(always[i].tok_s);
        assert!(ctl[0].tok_s > best(0) * 0.93, "whole {:?}", ctl[0]);
        assert!(ctl[1].tok_s > off[1].tok_s * 1.03, "early part {:?}", ctl[1]);
        assert!(ctl[2].tok_s > off[2].tok_s * 0.95, "late part {:?}", ctl[2]);
        assert!(ctl[0].switches <= 24, "no endless switching: {:?}", ctl[0]);
    }
}
