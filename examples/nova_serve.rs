//! Persistent Nova engine process for the chat bridge (`chat/nova_chat.py`).
//!
//! Loads the model once, then reads one request per stdin line:
//!   `gen <max_new> <temperature_milli> <id> <id> ...`
//! and reports `prefill_start prompt=<n> reused=<n>` and `prefill_end prefill_ms=<ms>`
//! before answering with `tok <id>` lines while generating, then
//!   `done <reason> prompt=<n> reused=<n> prefill_ms=<ms> generated=<n> decode_ms=<ms>`.
//! Errors are reported as `err <message>`. `quit` exits. `cancel` (sent while a
//! `gen` runs) stops it at the next token or prompt chunk: `done cancel ...`.
//! Why the process ended goes to stderr and to `NOVA_LIFECYCLE_LOG`.
//!
//! Pictures: `media <key> <frames> <width> <height> <file.rgb>` encodes raw RGB
//! frames (1 picture, or 2 consecutive video frames, sizes multiples of 32)
//! with the vision encoder (`NOVA_MMPROJ`, default: the `mmproj-*.gguf` next to
//! the model) and answers `done media key=<key> tokens=<n> ms=<ms>`. A `gen`
//! line then places it with the item `m<key>` among the token ids; the engine
//! expands it to `<n>` picture tokens.
//!
//! The token history stays in the KV cache: when a new request starts with
//! the tokens already fed, only the new suffix is prefilled.
//!
//! Latency round (r10.4): in-memory checkpoints at turn boundaries let a
//! request that leaves the history go back to the latest shared turn instead
//! of starting over (`NOVA_CHECKPOINTS`, see `Reuse`). Before each `done` the
//! engine prints `ckpts list=<pos>:<turns>,...`; `checkpoint`, `rewind <pos>`
//! and `ckpts` manage them (answer `done <command> pos=<n> ...`).

use nova_engine::{
    gguf::ModelFile,
    qwen4::Forward,
    spec::{Controller, Drafter, Source, SuffixDrafter},
    vision::Vision,
};
use std::{
    collections::{HashMap, VecDeque},
    env, io,
    io::{BufRead, Write},
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const USAGE: &str = "nova_serve <model.gguf> <context-tokens> <ram-weight-cache-MiB>";
/// `<|im_end|>` and `<|endoftext|>` in the Qwen4 vocabulary.
const STOP: [u32; 2] = [248_046, 248_044];
/// `<|image_pad|>`: what the n-gram embedding sees at picture positions.
const PAD: u32 = 248_056;
/// Encoded pictures kept for reuse.
const MEDIA_KEEP: usize = 64;
/// Engine build reported in `ready` and `done` lines (monitor).
const ENGINE_VERSION: &str = "r15";

/// Number of the last `gen` line read, and of the last one cancelled. Counting
/// them keeps a late `cancel` from hitting the request after it.
static GEN_READ: AtomicU64 = AtomicU64::new(0);
static GEN_CANCELLED: AtomicU64 = AtomicU64::new(0);

enum Input {
    Line(String, u64),
    End(String),
}

/// Reads stdin on its own thread, so `cancel` is seen while a request runs.
fn read_input() -> std::sync::mpsc::Receiver<Input> {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("nova-stdin".into())
        .spawn(move || {
            for line in io::stdin().lock().lines() {
                let line = match line {
                    Ok(line) => line,
                    Err(error) => {
                        let _ = send.send(Input::End(format!("stdin error: {error}")));
                        return;
                    }
                };
                if line.trim() == "cancel" {
                    GEN_CANCELLED.store(GEN_READ.load(Ordering::SeqCst), Ordering::SeqCst);
                    continue;
                }
                let number = if line.trim_start().starts_with("gen ") {
                    GEN_READ.fetch_add(1, Ordering::SeqCst) + 1
                } else {
                    0
                };
                if send.send(Input::Line(line, number)).is_err() {
                    return;
                }
            }
            // The bridge is gone: stop a running request too.
            GEN_CANCELLED.store(u64::MAX, Ordering::SeqCst);
            let _ = send.send(Input::End("stdin closed (the bridge ended or closed the pipe)".into()));
        })
        .expect("spawn the stdin thread");
    receive
}

/// One line about the life of this process, on stderr (when it still exists)
/// and appended to `NOVA_LIFECYCLE_LOG`.
fn lifecycle(message: &str) {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let line = format!("unix={stamp} engine pid={} {message}", std::process::id());
    let _ = writeln!(io::stderr(), "{line}");
    if let Some(path) = env::var_os("NOVA_LIFECYCLE_LOG") {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "{line}");
        }
    }
}

/// Speculative decoding settings (environment, read once).
///   NOVA_SPECULATIVE=1    turn speculative decoding on (Round 9 switch; NOVA_SPEC_MODE=lookup|dflash|auto also does)
///   NOVA_SPEC_MODE        off | lookup (default) | dflash | auto; dflash falls back to lookup when it cannot load
///   NOVA_SPEC_LENGTH      most drafted tokens per verify pass (1..7, default 4; DFlash drafts up to 7)
///   NOVA_SPEC_ADAPTIVE=0  always verify every available draft (no cost model)
///   NOVA_PROMPT_LOOKUP=0  disable the prompt-lookup drafter
///   NOVA_SMALL_BATCH=0    disable the batched verify path (speculation then stays off)
///   NOVA_BATCH_VERIFY=0   Round 9 per-lane verify instead of the Round 10 tiles (engine side)
///   NOVA_DFLASH_MODEL     DFlash 2 checkpoint (file or directory)
///   NOVA_SPEC_MIN_MATCH   shortest suffix match that may draft (default 3)
struct SpecConfig {
    on: bool,
    mode: &'static str,
    max_k: usize,
    min_match: usize,
    adaptive: bool,
    lookup: bool,
    dflash_wanted: bool,
    dflash_path: std::path::PathBuf,
    note: String,
}

impl SpecConfig {
    fn from_env() -> Self {
        let flag = |name: &str| env::var(name).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("on"));
        let off = |name: &str| env::var(name).is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off"));
        let mode_set = env::var("NOVA_SPEC_MODE").ok().map(|v| v.to_ascii_lowercase());
        let mode_raw = mode_set.clone().unwrap_or_else(|| "lookup".into());
        let wanted = (flag("NOVA_SPECULATIVE")
            || matches!(mode_set.as_deref(), Some("lookup" | "dflash" | "auto")))
            && mode_raw != "off"
            && !off("NOVA_SPECULATIVE");
        let mut note = String::new();
        let dflash_path = env::var_os("NOVA_DFLASH_MODEL")
            .or_else(|| env::var_os("NOVA_DFLASH_PATH"))
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::var_os("NOVA_MODELS_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from("models")).join("Qwen4-35B-A3B-Dflash2"));
        let mut dflash_wanted = false;
        let mode = match mode_raw.as_str() {
            "off" => "off",
            "dflash" | "auto" => {
                match nova_engine::spec::dflash_status(dflash_path.to_str()) {
                    Ok(()) => dflash_wanted = true,
                    Err(why) => note = why,
                }
                if mode_raw == "dflash" { "dflash" } else { "auto" }
            }
            "mtp" => {
                if let Err(why) = nova_engine::spec::mtp_status(false) {
                    note = why;
                }
                "lookup"
            }
            _ => "lookup",
        };
        let max_k = env::var("NOVA_SPEC_LENGTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if dflash_wanted { 7 } else { 4 })
            .clamp(1, nova_engine::spec::K_MAX.min(nova_engine::qwen4::MAX_BATCH_LANES - 1));
        let min_match = env::var("NOVA_SPEC_MIN_MATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
        let lookup = !off("NOVA_PROMPT_LOOKUP") && mode != "dflash";
        let on = wanted && (lookup || dflash_wanted) && !off("NOVA_SMALL_BATCH");
        if wanted && !on && note.is_empty() {
            note = "speculation requested but no drafter is enabled or NOVA_SMALL_BATCH=0".into();
        }
        let adaptive = !off("NOVA_SPEC_ADAPTIVE");
        Self { on, mode, max_k, min_match, adaptive, lookup, dflash_wanted, dflash_path, note }
    }
}

/// Speculative state kept across requests.
struct Spec {
    config: SpecConfig,
    drafter: SuffixDrafter,
    controller: Controller,
    drafts: Vec<u32>,
    dflash_drafts: Vec<u32>,
    batch_logits: Vec<f32>,
    /// The DFlash 2 drafter is loaded on the GPU.
    dflash: bool,
}

/// Per-request speculation statistics (reported in the `done` line).
#[derive(Default)]
struct SpecStats {
    passes: u64,
    drafted: u64,
    accepted: u64,
    committed_in_passes: u64,
    pass_ms: f64,
    single_steps: u64,
    single_ms: f64,
    refused: u64,
    last_k: usize,
    lookup_passes: u64,
    lookup_accepted: u64,
    dflash_passes: u64,
    dflash_accepted: u64,
    dflash_draft_ms: f64,
    /// Drafts made but not verified.
    dflash_unused: u64,
    probes: u64,
    /// Verify passes by lanes (2..=8) and accepted drafts by position.
    by_lanes: [u64; 9],
    accept_at: [u64; 8],
    /// NOVA_PASS_PROFILE=1: phase nanoseconds in plain steps and in passes.
    prof_single: Vec<u64>,
    prof_pass: Vec<u64>,
    /// Round 10.3: plain steps forced to measure the plain cost, drafts
    /// judged not worth verifying, time to commit DFlash tap rows, and the
    /// prediction (ms per token) of each pass against what it really cost.
    forced_plain: u64,
    skipped_drafts: u64,
    tap_ms: f64,
    predicted_ms: f64,
    predicted_tokens: f64,
    /// Decision changes (plain <-> speculative) inside the request.
    flips: u64,
    last_spec: bool,
}

/// `<|im_end|>` and the newline token that follows it between turns.
const IM_END: u32 = 248_046;
const NEWLINE: u32 = 198;

/// Latency round: sequence reuse kept across requests.
///
/// * In-memory checkpoints (`NOVA_CHECKPOINTS`, default 4, 0 = off) at turn
///   boundaries (right after `<|im_end|>\n`). A request that leaves the token
///   history (an agent's background fork, a retry of the same prompt, an
///   edited last message, a new chat with the same system prompt) goes back
///   to the latest checkpoint at or before the point where it differs instead
///   of starting over. Each one holds the DeltaNet states (~64 MiB); attention
///   caches are only truncated.
/// * `NOVA_COMMIT_STOP` (default on when checkpoints are on): after a reply
///   ends with `<|im_end|>`, feed `<|im_end|>\n` at once, so the finished turn
///   is a turn boundary the next request can checkpoint and come back to.
/// * `NOVA_INCREMENTAL_PREFILL=auto`: the short-prompt threshold follows the
///   measured cost of a prompt tile and of a small-batch token.
struct Reuse {
    items: Vec<nova_engine::qwen4::Checkpoint>,
    limit: usize,
    min_position: usize,
    commit_stop: bool,
    /// Round 11 (NOVA_PROMPT_CHECKPOINT, default on): also checkpoint the last
    /// turn boundary inside a new prompt (the end of the last user / tool
    /// turn, before `<|im_start|>assistant`), so a client that sends the reply
    /// back in another form (reasoning dropped, tool call re-serialised)
    /// re-reads only that reply.
    prompt_checkpoint: bool,
    prompt_checkpoint_min: usize,
    taken: u64,
    restored: u64,
    failed: u64,
    /// Adaptive incremental prefill: EMA of a prompt tile's cost (ms) and of
    /// one small-batch token (ms); `None` = fixed threshold from the environment.
    auto_crossover: bool,
    tile_ms: f64,
    small_ms_per_token: f64,
}

impl Reuse {
    fn from_env() -> Self {
        let limit = env::var("NOVA_CHECKPOINTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).min(32);
        let min_position = env::var("NOVA_CHECKPOINT_MIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
        let commit_stop = limit > 0 && env::var("NOVA_COMMIT_STOP").map_or(true, |v| v != "0");
        let prompt_checkpoint = limit > 0 && env::var("NOVA_PROMPT_CHECKPOINT").map_or(true, |v| v != "0");
        let prompt_checkpoint_min =
            env::var("NOVA_PROMPT_CHECKPOINT_MIN").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
        let auto_crossover = env::var("NOVA_INCREMENTAL_PREFILL").is_ok_and(|v| v.eq_ignore_ascii_case("auto"));
        Self {
            items: Vec::new(),
            limit,
            min_position,
            commit_stop,
            prompt_checkpoint,
            prompt_checkpoint_min,
            taken: 0,
            restored: 0,
            failed: 0,
            auto_crossover,
            // Starting point from the Round 10 telemetry: a 100-2000 token
            // prompt tile costs ~7-9 s (every expert is swept once), a
            // small-batch token ~33 ms.
            tile_ms: 8000.0,
            small_ms_per_token: 33.0,
        }
    }

    /// Short-prompt threshold for the incremental (small-batch) prefill path.
    fn incremental_limit(&self) -> usize {
        if self.auto_crossover {
            return (self.tile_ms / self.small_ms_per_token.max(1.0)).clamp(32.0, 1024.0) as usize;
        }
        env::var("NOVA_INCREMENTAL_PREFILL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0)
    }

    /// Learn from one prefill run of `tokens` text tokens that took `ms`.
    fn observe_prefill(&mut self, incremental: bool, tokens: usize, ms: f64) {
        if !self.auto_crossover || tokens == 0 || ms <= 0.0 {
            return;
        }
        if incremental {
            if tokens >= 8 {
                self.small_ms_per_token = 0.8 * self.small_ms_per_token + 0.2 * (ms / tokens as f64);
            }
        } else if (64..=2048).contains(&tokens) {
            // A tile this short costs about the same whatever its length.
            self.tile_ms = 0.8 * self.tile_ms + 0.2 * ms;
        }
    }

    fn clear(&mut self) {
        self.items.clear();
    }

    /// Round 11: the checkpoints a snapshot of a `len`-token sequence stores
    /// (the newest ones, plus the earliest: usually the system prompt).
    fn snapshot_points(&self, len: usize) -> Vec<&nova_engine::qwen4::Checkpoint> {
        let limit = snapshot_points_limit();
        let inside: Vec<&nova_engine::qwen4::Checkpoint> =
            self.items.iter().filter(|c| c.position() < len).collect();
        if limit == 0 || inside.is_empty() {
            return Vec::new();
        }
        if inside.len() <= limit {
            return inside;
        }
        let mut chosen = vec![inside[0]];
        chosen.extend_from_slice(&inside[inside.len() - (limit - 1).max(0)..]);
        chosen.truncate(limit);
        chosen
    }

    /// Round 11: after a snapshot load, its stored points become the
    /// in-memory checkpoints of the loaded sequence (sorted, bounded).
    fn adopt(&mut self, mut points: Vec<nova_engine::qwen4::Checkpoint>, len: usize) {
        self.items.clear();
        if self.limit == 0 {
            return;
        }
        points.retain(|c| c.position() <= len);
        points.sort_by_key(|c| c.position());
        points.dedup_by_key(|c| c.position());
        while points.len() > self.limit {
            points.remove(if points.len() > 1 { 1 } else { 0 });
        }
        self.items = points;
    }

    fn has(&self, position: usize) -> bool {
        self.items.iter().any(|c| c.position() == position)
    }

    /// Checkpoint the sequence (which holds `position` tokens) if it may be
    /// worth coming back to.
    fn take(&mut self, forward: &mut Forward<'_>, position: usize) {
        if self.limit == 0 || position < self.min_position || self.has(position) {
            return;
        }
        let started = Instant::now();
        match forward.checkpoint() {
            Ok(checkpoint) => {
                self.taken += 1;
                let at = self.items.iter().position(|c| c.position() > position).unwrap_or(self.items.len());
                self.items.insert(at, checkpoint);
                // Keep the earliest (usually the end of the system prompt,
                // shared by every chat of the agent) and the newest ones.
                while self.items.len() > self.limit {
                    let drop = if self.items.len() > 1 { 1 } else { 0 };
                    self.items.remove(drop);
                }
                let ms = started.elapsed().as_secs_f64() * 1e3;
                if ms > 50.0 {
                    eprintln!("checkpoint at {position} took {ms:.0} ms");
                }
            }
            Err(error) => {
                self.failed += 1;
                eprintln!("checkpoint at {position} failed: {error}");
            }
        }
    }

    /// Go back to the latest checkpoint at or before `limit` that does not
    /// split a picture of the new prompt (`keys`). Returns its position, or
    /// None when there is none (or the restore failed: the sequence is then
    /// empty and every checkpoint gone).
    fn rewind(&mut self, forward: &mut Forward<'_>, limit: usize, keys: &[u32]) -> Option<usize> {
        let index = self.items.iter().rposition(|c| {
            let p = c.position();
            p <= limit && p < keys.len() && !(p > 0 && keys[p] != 0 && keys[p - 1] == keys[p])
        })?;
        let position = self.items[index].position();
        if let Err(error) = forward.restore_checkpoint(&self.items[index]) {
            eprintln!("checkpoint restore at {position} failed, starting over: {error}");
            self.failed += 1;
            self.items.clear();
            return None;
        }
        self.restored += 1;
        // Checkpoints past this point belong to the abandoned branch.
        self.items.retain(|c| c.position() <= position);
        Some(position)
    }

    /// Exact-position restore (the `rewind` command).
    fn rewind_exact(&mut self, forward: &mut Forward<'_>, position: usize) -> Result<(), String> {
        let Some(index) = self.items.iter().position(|c| c.position() == position) else {
            return Err(format!("no checkpoint at {position}"));
        };
        if let Err(error) = forward.restore_checkpoint(&self.items[index]) {
            self.failed += 1;
            self.items.clear();
            return Err(format!("restore failed, sequence reset: {error}"));
        }
        self.restored += 1;
        self.items.retain(|c| c.position() <= position);
        Ok(())
    }

    /// `ckpts` line: each checkpoint as position:turns, where turns is the
    /// number of `<|im_end|>` tokens before it (the bridge maps that to text).
    fn line(&self, history: &[u32]) -> String {
        let list: Vec<String> = self
            .items
            .iter()
            .map(|c| {
                let p = c.position().min(history.len());
                format!("{}:{}", c.position(), history[..p].iter().filter(|&&t| t == IM_END).count())
            })
            .collect();
        format!(
            "ckpts list={} mib={} taken={} restored={} failed={} incremental_limit={}",
            if list.is_empty() { "-".to_string() } else { list.join(",") },
            self.items.iter().map(|c| c.bytes()).sum::<usize>() >> 20,
            self.taken,
            self.restored,
            self.failed,
            self.incremental_limit()
        )
    }
}

/// Round 12: which path fed each piece of a prompt.
#[derive(Default)]
struct PrefillPaths {
    pieces: usize,
    small_tokens: usize,
    small_ms: f64,
    tile_tokens: usize,
    tile_ms: f64,
    media_tokens: usize,
    media_ms: f64,
}

impl PrefillPaths {
    fn note(&mut self, small: bool, tokens: usize, ms: f64) {
        self.pieces += 1;
        if small {
            self.small_tokens += tokens;
            self.small_ms += ms;
        } else {
            self.tile_tokens += tokens;
            self.tile_ms += ms;
        }
    }

    /// `incremental` / `grouped` as before; `mixed` when both paths ran.
    fn mode(&self, incremental: bool) -> &'static str {
        match (self.small_tokens > 0, self.tile_tokens > 0) {
            (true, true) => "mixed",
            (true, false) => "incremental",
            (false, true) => "grouped",
            (false, false) => if incremental { "incremental" } else { "grouped" },
        }
    }

    fn fields(&self) -> String {
        format!(
            "prefill_pieces={} prefill_small_tokens={} prefill_small_ms={:.1} prefill_tile_tokens={} prefill_tile_ms={:.1} prefill_media_tokens={} prefill_media_ms={:.1}",
            self.pieces, self.small_tokens, self.small_ms, self.tile_tokens, self.tile_ms, self.media_tokens, self.media_ms
        )
    }
}

/// Round 12 switch (NOVA_PREFILL_PIECEWISE=0 = Round 10 rule: the short path
/// only when the whole new prompt is short).
fn piecewise_prefill() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env::var("NOVA_PREFILL_PIECEWISE").map_or(true, |v| v != "0"))
}

/// Round 11: the longest tail after a prompt boundary that is fed through the
/// small-batch path (`<|im_start|>assistant\n<think>` and similar).
const PROMPT_TAIL_SMALL: usize = 16;

/// Round 11: position right after the last `<|im_end|>\n` of `ids` that lies
/// in the part still to be fed (after `common`, before the last prompt token),
/// at least `min_new` tokens past `common` and at least `min_position` from
/// the start. None when there is none (or it is not worth a checkpoint).
fn prompt_boundary(ids: &[u32], keys: &[u32], common: usize, min_new: usize, min_position: usize) -> Option<usize> {
    let end = ids.len().checked_sub(1)?;
    let mut b = end;
    while b >= 2 && b > common {
        if ids[b - 2] == IM_END && ids[b - 1] == NEWLINE && keys.get(b - 1) == Some(&0) {
            break;
        }
        b -= 1;
    }
    (b > common && b >= 2 && b < end + 1 && b - common >= min_new && b >= min_position
        && ids[b - 2] == IM_END && ids[b - 1] == NEWLINE)
        .then_some(b)
}

/// True when `history` ends right after `<|im_end|>\n` (a turn boundary).
fn at_turn_boundary(history: &[u32], keys: &[u32]) -> bool {
    let n = history.len();
    n >= 2 && history[n - 2] == IM_END && history[n - 1] == NEWLINE && keys.get(n - 1) == Some(&0)
}

/// Round 10.3 (NOVA_DIAG_MARGIN_FILE): per emitted token, the gap between
/// the two largest logits it was chosen from (greedy near-ties show where
/// run-to-run numeric differences can change the text).
struct MarginDiag {
    path: Option<String>,
    rows: Vec<(u32, u32, f32)>,
}

impl MarginDiag {
    fn from_env() -> Self {
        Self { path: env::var("NOVA_DIAG_MARGIN_FILE").ok().filter(|p| !p.is_empty()), rows: Vec::new() }
    }

    fn note(&mut self, logits: &[f32], token: u32) {
        if self.path.is_none() {
            return;
        }
        let (mut a, mut b) = ((0usize, f32::NEG_INFINITY), (0usize, f32::NEG_INFINITY));
        for (i, &v) in logits.iter().enumerate() {
            if v > a.1 {
                b = a;
                a = (i, v);
            } else if v > b.1 {
                b = (i, v);
            }
        }
        let runner = if a.0 as u32 == token { b.0 } else { a.0 };
        self.rows.push((token, runner as u32, a.1 - b.1));
    }

    /// Fields for the `done` line, and one JSON line appended to the file.
    fn finish(&mut self, number: u64) -> String {
        let Some(path) = &self.path else { return String::new() };
        let min = self.rows.iter().map(|r| r.2).fold(f32::INFINITY, f32::min);
        let low = self.rows.iter().filter(|r| r.2 < 0.1).count();
        let toks: Vec<String> = self.rows.iter().map(|r| r.0.to_string()).collect();
        let second: Vec<String> = self.rows.iter().map(|r| r.1.to_string()).collect();
        let margins: Vec<String> = self.rows.iter().map(|r| format!("{:.4}", r.2)).collect();
        let line = format!(
            "{{\"request\":{number},\"toks\":[{}],\"second\":[{}],\"margin\":[{}]}}\n",
            toks.join(","),
            second.join(","),
            margins.join(",")
        );
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = f.write_all(line.as_bytes());
        }
        self.rows.clear();
        format!(" diag_min_margin={:.4} diag_low_margin={low}", if min.is_finite() { min } else { 0.0 })
    }
}

fn add_profile(total: &mut Vec<u64>, before: &[u64]) {
    let now = nova_engine::profile::raw();
    total.resize(now.len(), 0);
    for (sum, (a, b)) in total.iter_mut().zip(now.iter().zip(before)) {
        *sum += a.saturating_sub(*b);
    }
}

fn profile_line(label: &str, total: &[u64], count: u64) -> String {
    let mut phases: Vec<(&str, f64)> = nova_engine::profile::names()
        .iter()
        .zip(total)
        .map(|(&name, &ns)| (name, ns as f64 * 1e-6 / count.max(1) as f64))
        .filter(|&(_, ms)| ms >= 0.2)
        .collect();
    phases.sort_by(|a, b| b.1.total_cmp(&a.1));
    let phases: Vec<String> = phases.iter().map(|(n, ms)| format!("{n}={ms:.1}")).collect();
    format!("pass profile {label} n={count} ms_each[{}]", phases.join(" "))
}

struct Media {
    rows: Vec<f32>,
    nx: usize,
    ny: usize,
}

/// Encoded pictures by key; `handles` gives each key a number for the history.
#[derive(Default)]
struct MediaStore {
    items: HashMap<String, Media>,
    order: VecDeque<String>,
    handles: HashMap<String, u32>,
    names: Vec<String>,
}

impl MediaStore {
    fn handle(&mut self, key: &str) -> u32 {
        if let Some(&h) = self.handles.get(key) {
            return h;
        }
        self.names.push(key.to_string());
        let h = self.names.len() as u32; // 0 means text
        self.handles.insert(key.to_string(), h);
        h
    }
    fn insert(&mut self, key: String, media: Media) {
        if !self.items.contains_key(&key) {
            self.order.push_back(key.clone());
        }
        self.items.insert(key, media);
        while self.order.len() > MEDIA_KEEP {
            if let Some(old) = self.order.pop_front() {
                self.items.remove(&old);
            }
        }
    }
}

fn mmproj_path(model_path: &str) -> Option<std::path::PathBuf> {
    if let Ok(path) = env::var("NOVA_MMPROJ") {
        return Some(path.into());
    }
    let dir = std::path::Path::new(model_path).parent()?;
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
        })
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let trace = std::backtrace::Backtrace::force_capture();
        lifecycle(&format!("PANIC on thread {:?}: {info}\n{trace}", std::thread::current().name().unwrap_or("?")));
    }));
    lifecycle(&format!("start version={ENGINE_VERSION}"));
    match run() {
        Ok(reason) => lifecycle(&format!("exit code=0 reason: {reason}")),
        Err(error) => {
            lifecycle(&format!("exit code=1 error: {error}"));
            std::process::exit(1);
        }
    }
}

fn run() -> Result<String, Box<dyn std::error::Error>> {
    if let Some(class) = nova_engine::telemetry::raise_priority() {
        eprintln!("process priority: {class}");
    }
    let args: Vec<_> = env::args().skip(1).collect();
    let [model_path, context, cache_mib] = args.as_slice() else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    let context: usize = context.parse()?;
    let cache_bytes = cache_mib.parse::<usize>()? * 1024 * 1024;
    let process_start = Instant::now();
    let model = ModelFile::open(model_path)?;
    let model_open_ms = process_start.elapsed().as_millis();
    let forward_start = Instant::now();
    #[cfg(feature = "cuda")]
    let mut forward = {
        let mut options = nova_engine::qwen4::CudaOptions::default();
        if let Some(mib) = env::var("NOVA_CUDA_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
            options.weight_budget_bytes = mib * 1024 * 1024;
        }
        Forward::with_cuda(&model, context, cache_bytes, options)?
    };
    #[cfg(not(feature = "cuda"))]
    let mut forward = Forward::new(&model, context, cache_bytes)?;
    let forward_init_ms = forward_start.elapsed().as_millis();
    let mut logits = vec![0.0f32; forward.vocab_size()];
    let mut history: Vec<u32> = Vec::new();
    // Media handle of each history token (0 = text).
    let mut history_keys: Vec<u32> = Vec::new();
    let mut media = MediaStore::default();
    let mut vision: Option<Vision> = None;
    let mut rng = Rng::new();
    let config = SpecConfig::from_env();
    if !config.note.is_empty() {
        eprintln!("speculative: {}", config.note);
    }
    let mut spec = Spec {
        drafter: SuffixDrafter::new(config.min_match, 64),
        controller: Controller::new(config.max_k),
        drafts: Vec::new(),
        dflash_drafts: Vec::new(),
        batch_logits: Vec::new(),
        dflash: false,
        config,
    };
    let dflash_start = Instant::now();
    if spec.config.on && spec.config.dflash_wanted {
        let started = Instant::now();
        match forward.dflash_load(&spec.config.dflash_path) {
            Ok(true) => {
                spec.dflash = true;
                eprintln!(
                    "dflash: drafter loaded in {:.1} s ({} MiB VRAM)",
                    started.elapsed().as_secs_f64(),
                    forward.dflash_counters().map_or(0, |c| c.vram_bytes >> 20)
                );
            }
            Ok(false) => eprintln!("dflash: not loaded (no CUDA or not enough VRAM); using prompt lookup"),
            Err(error) => eprintln!("dflash: load failed: {error}; using prompt lookup"),
        }
        if !spec.dflash {
            spec.config.lookup = true;
        }
    }
    let dflash_ms = dflash_start.elapsed().as_millis();
    let mut reuse = Reuse::from_env();
    let out = io::stdout();
    {
        let mut o = out.lock();
        writeln!(
            o,
            "ready cuda={} context={context} engine={ENGINE_VERSION} cancel=1 spec={} spec_mode={} spec_len={} dflash={} ckpt={} ckpt_limit={} commit_stop={} snap_points={} prompt_ckpt={} load_ms={}",
            cfg!(feature = "cuda"),
            if spec.config.on { "on" } else { "off" },
            spec.config.mode,
            spec.config.max_k,
            if spec.dflash { "loaded" } else { "off" },
            u8::from(reuse.limit > 0),
            reuse.limit,
            u8::from(reuse.commit_stop),
            if reuse.limit > 0 { snapshot_points_limit() } else { 0 },
            u8::from(reuse.prompt_checkpoint),
            process_start.elapsed().as_millis(),
        )?;
        // Latency round: where the load time went (bridge: worker_startup_ms).
        writeln!(
            o,
            "load_phases model_open_ms={model_open_ms} forward_init_ms={forward_init_ms} dflash_ms={dflash_ms} total_ms={}",
            process_start.elapsed().as_millis()
        )?;
        o.flush()?;
    }
    let input = read_input();
    let mut reason = String::from("stdin thread ended");
    while let Ok(next) = input.recv() {
        let (line, number) = match next {
            Input::Line(line, number) => (line, number),
            Input::End(why) => {
                reason = why;
                break;
            }
        };
        let line = line.trim();
        if line == "quit" {
            reason = "quit command".into();
            break;
        }
        if line == "reset" {
            forward.reset();
            history.clear();
            history_keys.clear();
            reuse.clear();
            writeln!(out.lock(), "done reset")?;
            out.lock().flush()?;
            continue;
        }
        // Latency round: `checkpoint` keeps the sequence as it is now in
        // memory; `rewind <tokens>` goes back to the checkpoint at exactly
        // that many tokens (the bridge uses it to return to the main chat
        // after a background request); `ckpts` lists them.
        if line == "checkpoint" || line == "ckpts" || line.starts_with("rewind ") {
            let started = Instant::now();
            let result = if line == "checkpoint" {
                let before = reuse.taken;
                let at = history.len();
                if reuse.limit == 0 {
                    Err("checkpoints are off (NOVA_CHECKPOINTS=0)".to_string())
                } else {
                    reuse.take(&mut forward, at);
                    if reuse.taken > before || reuse.has(at) { Ok(at) } else { Err(format!("no checkpoint at {at}")) }
                }
            } else if line == "ckpts" {
                Ok(history.len())
            } else {
                match line["rewind ".len()..].trim().parse::<usize>() {
                    Ok(at) if at <= history.len() => match reuse.rewind_exact(&mut forward, at) {
                        Ok(()) => {
                            history.truncate(at);
                            history_keys.truncate(at);
                            Ok(at)
                        }
                        Err(why) => {
                            if why.contains("reset") {
                                // A failed restore reset the sequence.
                                history.clear();
                                history_keys.clear();
                            }
                            Err(why)
                        }
                    },
                    Ok(at) => Err(format!("{at} is past the sequence ({} tokens)", history.len())),
                    Err(_) => Err("expected: rewind <tokens>".to_string()),
                }
            };
            let mut o = out.lock();
            writeln!(o, "{}", reuse.line(&history))?;
            match result {
                Ok(at) => writeln!(
                    o,
                    "done {} pos={at} tokens={} ms={}",
                    line.split_whitespace().next().unwrap_or("ckpts"),
                    history.len(),
                    started.elapsed().as_millis()
                )?,
                Err(why) => writeln!(o, "err {}: {why}", line.split_whitespace().next().unwrap_or("ckpts"))?,
            }
            o.flush()?;
            continue;
        }
        // Chat snapshots: `save <path>` / `load <path>` write or restore the
        // whole sequence (engine state + token history).
        if let Some(path) = line.strip_prefix("save ") {
            let started = Instant::now();
            let points = reuse.snapshot_points(history.len());
            let result = save_snapshot(&mut forward, &history, &history_keys, &media, path.trim(), &points);
            let mut o = out.lock();
            match result {
                Ok(bytes) => writeln!(
                    o,
                    "done save tokens={} bytes={bytes} ms={} points={}",
                    history.len(),
                    started.elapsed().as_millis(),
                    point_list(points.iter().map(|c| c.position()))
                )?,
                Err(error) => writeln!(o, "err save: {error}")?,
            }
            o.flush()?;
            continue;
        }
        if let Some(rest) = line.strip_prefix("load ") {
            // Round 11: `load <path> [<pos>]`; with <pos>, go back to the
            // checkpoint stored in the file at exactly that many tokens.
            let started = Instant::now();
            let (path, target) = split_load_args(rest);
            let result = load_snapshot(&mut forward, &mut media, path);
            // The loaded sequence replaces the one the checkpoints belong to.
            reuse.clear();
            let result = result.and_then(|(ids, keys, points)| {
                reuse.adopt(points, ids.len());
                match target {
                    Some(pos) if pos != ids.len() => match reuse.rewind_exact(&mut forward, pos) {
                        Ok(()) => Ok((ids[..pos].to_vec(), keys[..pos].to_vec())),
                        Err(why) => Err(io::Error::other(format!("point {pos}: {why}"))),
                    },
                    _ => Ok((ids, keys)),
                }
            });
            let mut o = out.lock();
            match result {
                Ok((ids, keys)) => {
                    history = ids;
                    history_keys = keys;
                    writeln!(o, "{}", reuse.line(&history))?;
                    writeln!(
                        o,
                        "done load tokens={} ms={} points={}",
                        history.len(),
                        started.elapsed().as_millis(),
                        point_list(reuse.items.iter().map(|c| c.position()))
                    )?;
                }
                Err(error) => {
                    // Never keep a half-replaced sequence.
                    forward.reset();
                    history.clear();
                    history_keys.clear();
                    reuse.clear();
                    writeln!(o, "err load: {error}")?;
                }
            }
            o.flush()?;
            continue;
        }
        if let Some(rest) = line.strip_prefix("media ") {
            let started = Instant::now();
            let result = encode_media(rest, &model_path, &mut vision, &mut media);
            let mut o = out.lock();
            match result {
                Ok((key, tokens)) => writeln!(
                    o,
                    "done media key={key} tokens={tokens} ms={}",
                    started.elapsed().as_millis()
                )?,
                Err(error) => writeln!(o, "err media: {error}")?,
            }
            o.flush()?;
            continue;
        }
        let mut parts = line.split_whitespace();
        if parts.next() != Some("gen") {
            writeln!(out.lock(), "err expected: gen <max_new> <temp_milli> <ids...>")?;
            out.lock().flush()?;
            continue;
        }
        let items: Vec<&str> = parts.collect();
        let head: Result<Vec<u64>, _> = items.iter().take(2).map(|v| v.parse::<u64>()).collect();
        let Ok(head) = head else {
            writeln!(out.lock(), "err bad number")?;
            out.lock().flush()?;
            continue;
        };
        if items.len() < 3 {
            writeln!(out.lock(), "err empty prompt")?;
            out.lock().flush()?;
            continue;
        }
        let max_new = head[0] as usize;
        let temperature = head[1] as f32 / 1000.0;
        let mut ids: Vec<u32> = Vec::new();
        let mut keys: Vec<u32> = Vec::new();
        let mut problem = None;
        for item in &items[2..] {
            if let Some(key) = item.strip_prefix('m') {
                match media.items.get(key) {
                    Some(m) => {
                        let n = m.nx * m.ny;
                        let h = media.handle(key);
                        ids.extend(std::iter::repeat(PAD).take(n));
                        keys.extend(std::iter::repeat(h).take(n));
                    }
                    None => problem = Some(format!("unknown media {key} (send `media` first)")),
                }
            } else if let Ok(id) = item.parse::<u32>() {
                ids.push(id);
                keys.push(0);
            } else {
                problem = Some("bad number".to_string());
            }
        }
        if ids.last().is_some_and(|_| keys.last() != Some(&0)) {
            problem = Some("the prompt must end with text".to_string());
        }
        if let Some(problem) = problem {
            writeln!(out.lock(), "err {problem}")?;
            out.lock().flush()?;
            continue;
        }
        if ids.iter().any(|&t| t as usize >= forward.vocab_size()) {
            writeln!(out.lock(), "err token outside vocabulary")?;
            out.lock().flush()?;
            continue;
        }
        if ids.len() + max_new > context {
            writeln!(
                out.lock(),
                "err conversation too long ({} + {max_new} > {context} tokens)",
                ids.len()
            )?;
            out.lock().flush()?;
            continue;
        }
        if let Err(error) = generate(
            &mut forward,
            &mut history,
            &mut history_keys,
            &ids,
            &keys,
            &media,
            max_new,
            temperature,
            &mut logits,
            &mut rng,
            &mut spec,
            &mut reuse,
            &out,
            number,
        ) {
            forward.reset();
            history.clear();
            history_keys.clear();
            reuse.clear();
            eprintln!("request failed, state reset: {error}");
            writeln!(out.lock(), "err {error}")?;
            out.lock().flush()?;
        }
    }
    Ok(reason)
}

/// Writes `<path>.tmp`, then renames it, so a crash never leaves half a file.
fn save_snapshot(
    forward: &mut Forward<'_>,
    history: &[u32],
    keys: &[u32],
    media: &MediaStore,
    path: &str,
    points: &[&nova_engine::qwen4::Checkpoint],
) -> io::Result<u64> {
    let temp = format!("{path}.tmp");
    {
        let file = std::fs::File::create(&temp)?;
        let mut w = io::BufWriter::with_capacity(8 << 20, file);
        w.write_all(&(history.len() as u64).to_le_bytes())?;
        for &id in history {
            w.write_all(&id.to_le_bytes())?;
        }
        forward.save_state(&mut w)?;
        // Picture runs: which history tokens came from which picture key.
        let mut runs = Vec::new();
        let mut i = 0;
        while i < keys.len() {
            let n = keys[i..].iter().take_while(|&&k| k == keys[i]).count();
            if keys[i] != 0 {
                runs.push((i, n, media.names[keys[i] as usize - 1].clone()));
            }
            i += n;
        }
        if !runs.is_empty() {
            w.write_all(b"NOVAKEYS")?;
            w.write_all(&(runs.len() as u64).to_le_bytes())?;
            for (start, len, name) in runs {
                w.write_all(&(start as u64).to_le_bytes())?;
                w.write_all(&(len as u64).to_le_bytes())?;
                w.write_all(&(name.len() as u64).to_le_bytes())?;
                w.write_all(name.as_bytes())?;
            }
        }
        // Round 11: multi-point snapshot. Older engines stop reading before
        // this record, so the file stays loadable by them.
        if !points.is_empty() {
            w.write_all(POINTS_TAG)?;
            w.write_all(&(points.len() as u64).to_le_bytes())?;
            for point in points {
                point.write_to(&mut w)?;
            }
        }
        w.flush()?;
    }
    std::fs::rename(&temp, path)?;
    Ok(std::fs::metadata(path)?.len())
}

#[allow(clippy::type_complexity)]
fn load_snapshot(
    forward: &mut Forward<'_>,
    media: &mut MediaStore,
    path: &str,
) -> io::Result<(Vec<u32>, Vec<u32>, Vec<nova_engine::qwen4::Checkpoint>)> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let mut r = io::BufReader::with_capacity(8 << 20, file);
    let mut word = [0u8; 8];
    r.read_exact(&mut word)?;
    let count = u64::from_le_bytes(word) as usize;
    if count > 1 << 24 {
        forward.reset();
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad token count"));
    }
    let mut ids = Vec::with_capacity(count);
    let mut id = [0u8; 4];
    for _ in 0..count {
        r.read_exact(&mut id)?;
        ids.push(u32::from_le_bytes(id));
    }
    forward.load_state(&mut r)?;
    if forward.position() != ids.len() {
        forward.reset();
        return Err(io::Error::new(io::ErrorKind::InvalidData, "history does not match the state"));
    }
    let mut keys = vec![0u32; ids.len()];
    let mut points = Vec::new();
    let mut tag = [0u8; 8];
    let mut have_tag = r.read_exact(&mut tag).is_ok();
    if have_tag && &tag == b"NOVAKEYS" {
        let mut word = [0u8; 8];
        let mut next = |r: &mut io::BufReader<std::fs::File>| -> io::Result<u64> {
            r.read_exact(&mut word)?;
            Ok(u64::from_le_bytes(word))
        };
        let runs = next(&mut r)?;
        for _ in 0..runs {
            let (start, len, name_len) = (next(&mut r)? as usize, next(&mut r)? as usize, next(&mut r)? as usize);
            if start + len > keys.len() || name_len > 4096 {
                forward.reset();
                return Err(io::Error::new(io::ErrorKind::InvalidData, "bad picture runs"));
            }
            let mut name = vec![0u8; name_len];
            r.read_exact(&mut name)?;
            let h = media.handle(&String::from_utf8_lossy(&name));
            keys[start..start + len].fill(h);
        }
        have_tag = r.read_exact(&mut tag).is_ok();
    }
    if have_tag && &tag == POINTS_TAG && points_enabled() {
        let mut word = [0u8; 8];
        r.read_exact(&mut word)?;
        let count = u64::from_le_bytes(word) as usize;
        if count > 64 {
            forward.reset();
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad point count"));
        }
        for _ in 0..count {
            match nova_engine::qwen4::Checkpoint::read_from(&mut r) {
                // Only points inside this sequence and not inside a picture.
                Ok(point) if point.position() > 0 && point.position() <= ids.len() => {
                    let p = point.position();
                    if p == ids.len() || keys[p] == 0 || keys[p - 1] != keys[p] {
                        points.push(point);
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    // A damaged point record: the full state is still good.
                    eprintln!("snapshot points ignored: {error}");
                    points.clear();
                    break;
                }
            }
        }
    }
    Ok((ids, keys, points))
}

/// Round 11: record tag of the checkpoint list in a snapshot file.
const POINTS_TAG: &[u8; 8] = b"NOVAPTS1";

/// Round 11 switch: NOVA_SNAPSHOT_POINTS=<n> stores up to n in-memory
/// checkpoints in each snapshot (default 4, 0 = off, old file layout).
fn snapshot_points_limit() -> usize {
    env::var("NOVA_SNAPSHOT_POINTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).min(32)
}

fn points_enabled() -> bool {
    snapshot_points_limit() > 0
}

fn point_list(points: impl Iterator<Item = usize>) -> String {
    let list: Vec<String> = points.map(|p| p.to_string()).collect();
    if list.is_empty() { "-".to_string() } else { list.join(",") }
}

/// `load` arguments: the path (may contain spaces) and an optional trailing
/// token count. A path that ends in a number is taken whole when the bridge
/// sends no position (paths always end in `.state`).
fn split_load_args(rest: &str) -> (&str, Option<usize>) {
    let rest = rest.trim();
    if let Some((path, last)) = rest.rsplit_once(' ') {
        if let Ok(pos) = last.parse::<usize>() {
            if !path.trim().is_empty() {
                return (path.trim(), Some(pos));
            }
        }
    }
    (rest, None)
}

#[allow(clippy::too_many_arguments)]
fn generate(
    forward: &mut Forward<'_>,
    history: &mut Vec<u32>,
    history_keys: &mut Vec<u32>,
    ids: &[u32],
    keys: &[u32],
    media: &MediaStore,
    max_new: usize,
    temperature: f32,
    logits: &mut [f32],
    rng: &mut Rng,
    spec: &mut Spec,
    reuse: &mut Reuse,
    out: &io::Stdout,
    number: u64,
) -> io::Result<()> {
    let cancelled = || GEN_CANCELLED.load(Ordering::SeqCst) >= number;
    let match_started = Instant::now();
    let mut common = history
        .iter()
        .zip(history_keys.iter())
        .zip(ids.iter().zip(keys))
        .take_while(|((a, ka), (b, kb))| a == b && ka == kb)
        .count();
    // A picture is fed whole: never resume in the middle of one.
    let mid_picture = common > 0 && common < ids.len() && keys[common] != 0 && keys[common - 1] == keys[common];
    let matched = common;
    let mut rewound = 0;
    let mut restore_ms = 0.0;
    // The last prompt token must be fed to get logits, so it can't be reused.
    if common < history.len() || common >= ids.len() || mid_picture {
        // Latency round: back to the latest checkpoint the request still
        // shares, instead of the whole prompt again.
        let restore_started = Instant::now();
        let limit = if mid_picture { common - 1 } else { common.min(ids.len() - 1) };
        match reuse.rewind(forward, limit, keys) {
            Some(position) => {
                history.truncate(position);
                history_keys.truncate(position);
                common = position;
                rewound = position;
            }
            None => {
                forward.reset();
                history.clear();
                history_keys.clear();
                reuse.clear();
                common = 0;
            }
        }
        restore_ms = restore_started.elapsed().as_secs_f64() * 1e3;
    }
    // A finished turn this request builds on: keep it, so a request that
    // leaves this conversation here (another branch, a retry) can come back.
    let checkpoint_started = Instant::now();
    if common == history.len() && common < ids.len() && at_turn_boundary(history, history_keys) {
        reuse.take(forward, common);
    }
    // Round 11: the last turn boundary inside the new part of the prompt.
    let boundary = if reuse.prompt_checkpoint {
        prompt_boundary(ids, keys, common, reuse.prompt_checkpoint_min.max(1), reuse.min_position)
    } else {
        None
    };
    let checkpoint_ms = checkpoint_started.elapsed().as_secs_f64() * 1e3;
    {
        let mut o = out.lock();
        writeln!(
            o,
            "prefill_start prompt={} reused={common} matched={matched} rewind={rewound} restore_ms={restore_ms:.1} \
             checkpoint_ms={checkpoint_ms:.1} prefix_match_ms={:.1} new={}",
            ids.len(),
            match_started.elapsed().as_secs_f64() * 1e3,
            ids.len() - common
        )?;
        o.flush()?;
    }
    let started = Instant::now();
    let (prefix, last) = (&ids[common..ids.len() - 1], ids[ids.len() - 1]);
    // Feed whole prefill tiles at a time and report progress after each, so
    // the monitor can show a live prefill speed. Tile-sized chunks keep the
    // same tiling as one big call.
    let batch = forward.prompt_batch_size().max(1);
    let chunk = batch * 1024usize.div_ceil(batch);
    let prefix_keys = &keys[common..ids.len() - 1];
    let mut done = 0;
    let mut at = 0;
    let mut incremental = false;
    // Round 12: how the new part of the prompt was fed (telemetry).
    let mut pf = PrefillPaths::default();
    while at < prefix.len() {
        if cancelled() {
            // `history` holds exactly what was fed, so a retry of the same
            // prompt goes on from here.
            let mut o = out.lock();
            writeln!(o, "{}", reuse.line(history))?;
            writeln!(
                o,
                "done cancel prompt={} reused={common} prefill_ms={} generated=0 decode_ms=0 engine={ENGINE_VERSION}",
                ids.len(),
                started.elapsed().as_millis()
            )?;
            return o.flush();
        }
        let key = prefix_keys[at];
        let run = prefix_keys[at..].iter().take_while(|&&k| k == key).count();
        let mut run = if key == 0 { run.min(chunk) } else { run };
        // Round 11: end a piece exactly at the prompt's last turn boundary.
        let mut tail_piece = false;
        if let Some(b) = boundary {
            let here = common + at;
            if key == 0 && here < b && here + run > b {
                run = b - here;
            }
            tail_piece = key == 0 && here >= b;
        }
        let part = &prefix[at..at + run];
        if key == 0 {
            let short_limit = reuse.incremental_limit();
            let piece_started = Instant::now();
            // The few tokens after the boundary (`<|im_start|>assistant\n`)
            // go through the small-batch path instead of a whole prompt tile.
            // Round 12 (NOVA_PREFILL_PIECEWISE, default on): the choice is
            // made per text piece, so a short piece between two pictures or
            // after a checkpoint split does not pay a whole prompt tile.
            let piecewise = piecewise_prefill() && common + at > 0 && short_limit > 0 && part.len() <= short_limit;
            let small = (common > 0 && short_limit > 0 && prefix.len() <= short_limit)
                || (tail_piece && part.len() <= PROMPT_TAIL_SMALL)
                || piecewise;
            if small {
                // Round 10: short follow-up via the small-batch path.
                forward.advance_small(part)?;
                incremental = true;
            } else {
                forward.advance_prompt(part)?;
            }
            let piece_ms = piece_started.elapsed().as_secs_f64() * 1e3;
            reuse.observe_prefill(small, part.len(), piece_ms);
            pf.note(small, part.len(), piece_ms);
        } else {
            let media_started = Instant::now();
            let name = &media.names[key as usize - 1];
            let m = media
                .items
                .get(name)
                .ok_or_else(|| io::Error::other(format!("picture {name} is no longer loaded")))?;
            if m.nx * m.ny != run {
                return Err(io::Error::other("picture size changed"));
            }
            forward.advance_media(PAD, m.rows.clone(), m.nx, m.ny)?;
            pf.media_ms += media_started.elapsed().as_secs_f64() * 1e3;
            pf.media_tokens += run;
        }
        history.extend_from_slice(part);
        history_keys.extend_from_slice(&prefix_keys[at..at + run]);
        at += run;
        done += run;
        if boundary == Some(history.len()) && at_turn_boundary(history, history_keys) {
            let taken = Instant::now();
            reuse.take(forward, history.len());
            let ms = taken.elapsed().as_secs_f64() * 1e3;
            if ms > 50.0 {
                eprintln!("prompt checkpoint at {} took {ms:.0} ms", history.len());
            }
        }
        if done < prefix.len() {
            let mut o = out.lock();
            writeln!(o, "prefill_progress done={done} ms={}", started.elapsed().as_millis())?;
            o.flush()?;
        }
    }
    forward.forward_token(last, logits)?;
    history.push(last);
    history_keys.push(0);
    let prefill_ms = started.elapsed().as_millis();
    {
        let mut o = out.lock();
        writeln!(o, "prefill_end prefill_ms={prefill_ms}")?;
        o.flush()?;
    }
    let decode_start = Instant::now();
    let mut generated = 0;
    let mut reason = "length";
    let mut stop_token = 0u32;
    // Per-token latency percentiles and stall capture (stderr `stall` lines).
    let mut meter = nova_engine::telemetry::TokenMeter::new("serve");
    let mut sample_ns = 0u64;
    let mut first = true;
    let mut stats = SpecStats::default();
    // Round 9: a token already sampled from verified logits (the first
    // mismatch of a verify pass) is used instead of sampling again, so the
    // sampler and its RNG run exactly once per emitted token, as in plain
    // decoding.
    let mut presampled: Option<u32> = None;
    // Expert-source counters at decode start (per-request deltas in `done`).
    let experts0 = forward.expert_stats();
    let gpu0 = forward.cuda_stats().map_or(0, |c| c.routed_hits);
    let fallback0 = forward.prefill_fallback();
    let rescue0 = forward.cuda_stats().map_or((0, 0), |c| (c.prefill_rescues, c.prefill_rescued));
    let refusals0 = forward.cuda_stats().map_or(0, |c| c.vram_refusals);
    let batch0 = forward.batch_counters();
    let mut diag = MarginDiag::from_env();
    let vocab = logits.len();
    let speculate = spec.config.on;
    spec.controller.begin_request();
    let profiling = env::var("NOVA_PASS_PROFILE").is_ok_and(|v| v == "1");
    'decode: loop {
        if cancelled() {
            reason = "cancel";
            break;
        }
        let token = match presampled.take() {
            Some(token) => token,
            None => {
                let sampled = Instant::now();
                let token = sample(logits, temperature, rng);
                sample_ns += sampled.elapsed().as_nanos() as u64;
                diag.note(logits, token);
                token
            }
        };
        generated += 1;
        {
            let mut o = out.lock();
            writeln!(o, "tok {token}")?;
            o.flush()?;
        }
        if STOP.contains(&token) {
            reason = "stop";
            stop_token = token;
            break;
        }
        if generated >= max_new {
            break;
        }
        if first {
            meter.start(forward.telemetry_counters());
            first = false;
        }
        // Drafts: tokens that may follow `token`, from prompt lookup and/or
        // the DFlash 2 drafter. Never more than the tokens still allowed, so
        // a pass never runs past max_new.
        let mut choice = nova_engine::spec::Choice::default();
        let mut matched = 0;
        let mut draft_ms = 0.0;
        // Round 10.3: every cost of the step is timed, so plain and
        // speculative steps are compared on the same terms.
        let mut tap_ms = 0.0;
        if speculate && spec.dflash {
            // Commit the tap rows of tokens decoded since the last step.
            let committed = Instant::now();
            let mut none = Vec::new();
            forward.dflash_draft(token, 0, &mut none)?;
            tap_ms = committed.elapsed().as_secs_f64() * 1e3;
            stats.tap_ms += tap_ms;
        }
        let calibrate = speculate && spec.config.adaptive && spec.controller.needs_plain();
        if calibrate {
            stats.forced_plain += 1;
        }
        if speculate && !calibrate && forward.batch_ready() && forward.position() + 2 <= forward_limit(forward) {
            let room = (max_new - generated)
                .min(forward_limit(forward).saturating_sub(forward.position() + 1))
                .min(spec.config.max_k);
            if spec.config.lookup && (!spec.config.adaptive || spec.controller.wants_lookup()) {
                history.push(token);
                let (available, m) = spec.drafter.propose(history, room, &mut spec.drafts);
                history.pop();
                matched = m;
                if available > 0 {
                    choice = if spec.config.adaptive {
                        spec.controller.choose(available, matched)
                    } else {
                        nova_engine::spec::Choice { k: available, source: Source::Lookup, ..Default::default() }
                    };
                }
            }
            // DFlash when lookup has no confident draft (auto) or always (dflash).
            let lookup_strong = choice.k > 0 && matched >= 8;
            if spec.dflash && room > 0 && !lookup_strong
                && (!spec.config.adaptive || spec.controller.wants_draft())
            {
                let drafted = Instant::now();
                let n = forward.dflash_draft(token, room, &mut spec.dflash_drafts)?;
                draft_ms = drafted.elapsed().as_secs_f64() * 1e3;
                spec.controller.observe_draft(Source::DFlash, draft_ms);
                stats.dflash_draft_ms += draft_ms;
                if n > 0 {
                    let dchoice = if spec.config.adaptive {
                        spec.controller.choose_dflash(forward.dflash_confidence())
                    } else {
                        nova_engine::spec::Choice { k: n, source: Source::DFlash, ..Default::default() }
                    };
                    if dchoice.k > 0 && (choice.k == 0 || dchoice.tokens_per_ms > choice.tokens_per_ms) {
                        choice = dchoice;
                        matched = 0;
                        std::mem::swap(&mut spec.drafts, &mut spec.dflash_drafts);
                    }
                }
                if choice.source != Source::DFlash || choice.k == 0 {
                    // Drafted but not verified: only its time is booked.
                    spec.controller.settle(Source::DFlash, 0, 0.0, draft_ms + tap_ms);
                    stats.dflash_unused += 1;
                    stats.skipped_drafts += u64::from(choice.k == 0);
                }
            }
        }
        let speculative = choice.k > 0;
        if speculative != stats.last_spec && (stats.passes + stats.single_steps) > 0 {
            stats.flips += 1;
        }
        stats.last_spec = speculative;
        if choice.k == 0 {
            let step = Instant::now();
            let before = nova_engine::profile::raw();
            forward.forward_token(token, logits)?;
            if profiling {
                add_profile(&mut stats.prof_single, &before);
            }
            // A plain step after an unused draft carries no tap time of its
            // own (booked with the draft).
            let ms = step.elapsed().as_secs_f64() * 1e3 + if draft_ms > 0.0 { 0.0 } else { tap_ms };
            spec.controller.observe_single(ms);
            stats.single_steps += 1;
            stats.single_ms += ms;
            meter.token(forward.telemetry_counters(), forward.position());
            history.push(token);
            history_keys.push(0);
            continue;
        }
        // Verify pass: lane 0 is `token` (committed), lanes 1..=k the drafts.
        let k = choice.k;
        let mut lanes = Vec::with_capacity(k + 1);
        lanes.push(token);
        lanes.extend_from_slice(&spec.drafts[..k]);
        spec.batch_logits.resize((k + 1) * vocab, 0.0);
        let pass = Instant::now();
        let before = nova_engine::profile::raw();
        if !forward.forward_batch(&lanes, &mut spec.batch_logits)? {
            // Path unavailable right now (VRAM for snapshots, CPU state):
            // a plain step, exactly as without speculation.
            stats.refused += 1;
            spec.controller.settle(choice.source, 0, 0.0, draft_ms + tap_ms);
            let step = Instant::now();
            forward.forward_token(token, logits)?;
            let ms = step.elapsed().as_secs_f64() * 1e3;
            spec.controller.observe_single(ms);
            stats.single_steps += 1;
            stats.single_ms += ms;
            meter.token(forward.telemetry_counters(), forward.position());
            history.push(token);
            history_keys.push(0);
            continue;
        }
        history.push(token);
        history_keys.push(0);
        stats.passes += 1;
        stats.drafted += k as u64;
        stats.last_k = k;
        stats.by_lanes[(k + 1).min(8)] += 1;
        if choice.probe {
            stats.probes += 1;
        }
        // Lane i's logits are the distribution after lanes 0..=i. Sample each
        // in order with the normal sampler; a draft is accepted when it equals
        // the sampled token, and only accepted (verified) tokens are emitted.
        let mut keep = 1;
        let mut accepted = 0;
        let mut finished = false;
        for i in 0..k {
            let sampled = Instant::now();
            let x = sample(&spec.batch_logits[i * vocab..(i + 1) * vocab], temperature, rng);
            sample_ns += sampled.elapsed().as_nanos() as u64;
            diag.note(&spec.batch_logits[i * vocab..(i + 1) * vocab], x);
            if x != lanes[i + 1] {
                presampled = Some(x);
                break;
            }
            accepted += 1;
            generated += 1;
            {
                let mut o = out.lock();
                writeln!(o, "tok {x}")?;
                o.flush()?;
            }
            if STOP.contains(&x) {
                reason = "stop";
                stop_token = x;
                finished = true;
                break;
            }
            if generated >= max_new {
                finished = true;
                break;
            }
            // Accepted and the generation goes on: its lane stays fed.
            keep += 1;
            history.push(x);
            history_keys.push(0);
        }
        forward.rollback_batch(keep)?;
        if presampled.is_none() && !finished {
            // Every draft accepted: the last lane's logits are the next step's.
            logits.copy_from_slice(&spec.batch_logits[k * vocab..(k + 1) * vocab]);
        }
        let ms = pass.elapsed().as_secs_f64() * 1e3;
        if profiling {
            add_profile(&mut stats.prof_pass, &before);
        }
        spec.controller.observe(&choice, accepted, matched, ms);
        let own_draft_ms = if choice.source == Source::DFlash { draft_ms } else { 0.0 };
        spec.controller.settle_predicted(
            choice.source,
            accepted + 1,
            ms,
            own_draft_ms + tap_ms,
            Some(choice.predicted_ms_per_token),
        );
        stats.predicted_ms += choice.predicted_ms_per_token * choice.expected_tokens;
        stats.predicted_tokens += choice.expected_tokens;
        match choice.source {
            Source::Lookup => {
                stats.lookup_passes += 1;
                stats.lookup_accepted += accepted as u64;
            }
            Source::DFlash => {
                stats.dflash_passes += 1;
                stats.dflash_accepted += accepted as u64;
            }
        }
        for i in 0..accepted.min(8) {
            stats.accept_at[i] += 1;
        }
        stats.accepted += accepted as u64;
        stats.committed_in_passes += keep as u64;
        stats.pass_ms += ms;
        meter.token(forward.telemetry_counters(), forward.position());
        if finished {
            break 'decode;
        }
    }
    if profiling {
        eprintln!("{}", profile_line("single", &stats.prof_single, stats.single_steps));
        eprintln!("{}", profile_line("pass", &stats.prof_pass, stats.passes));
        if let Some(c) = forward.dflash_counters() {
            let each = c.part_ms.map(|ms| ms / c.drafts.max(1) as f64);
            eprintln!(
                "dflash drafts={} ms_each[network={:.1} head={:.1} topk={:.1} selector={:.1} commit={:.1}]",
                c.drafts, each[0], each[1], each[2], each[3], each[4]
            );
        }
    }
    let decode_ms = decode_start.elapsed().as_millis();
    let effective = if decode_ms > 0 { generated as f64 * 1000.0 / decode_ms as f64 } else { 0.0 };
    // Round 10.3: per-request deltas (Round 10.2 printed engine totals).
    let counters = {
        let now = forward.batch_counters();
        nova_engine::qwen4::BatchCounters {
            passes: now.passes - batch0.passes,
            lanes: now.lanes - batch0.lanes,
            rollbacks: now.rollbacks - batch0.rollbacks,
            rolled_back_tokens: now.rolled_back_tokens - batch0.rolled_back_tokens,
            refused: now.refused - batch0.refused,
            cpu_union_experts: now.cpu_union_experts - batch0.cpu_union_experts,
            cpu_lane_experts: now.cpu_lane_experts - batch0.cpu_lane_experts,
            snapshot_bytes: now.snapshot_bytes,
            hot_uploads: now.hot_uploads - batch0.hot_uploads,
            hot_evictions: now.hot_evictions - batch0.hot_evictions,
            dropped_lane_uses: now.dropped_lane_uses - batch0.dropped_lane_uses,
        }
    };
    let experts1 = forward.expert_stats();
    let fallback1 = forward.prefill_fallback();
    let rescue1 = forward.cuda_stats().map_or((0, 0), |c| (c.prefill_rescues, c.prefill_rescued));
    let gpu_uses = forward.cuda_stats().map_or(0, |c| c.routed_hits).saturating_sub(gpu0) / 3;
    let ram_hits = experts1.hits.saturating_sub(experts0.hits);
    let misses = experts1.misses.saturating_sub(experts0.misses);
    let uses = (gpu_uses + ram_hits + misses).max(1) as f64;
    let prefetched = experts1.prefetched.saturating_sub(experts0.prefetched);
    let prefetch_used = experts1.prefetch_used.saturating_sub(experts0.prefetch_used);
    // GPU hits are counted per lane, RAM/SSD uses once per distinct expert of
    // a verify pass: gpu_expert_pct is not comparable between plain decoding
    // and speculation. gpu_expert_lane_pct counts every lane's CPU experts
    // (same as plain decoding, where union = lane).
    let cpu_lane_uses = (ram_hits + misses).saturating_sub(counters.cpu_union_experts) + counters.cpu_lane_experts;
    let memory_fields = format!(
        "gpu_expert_pct={:.1} ram_expert_pct={:.1} ssd_expert_pct={:.1} ssd_read_mib={} prefetched={} prefetch_used={} \
         prefetch_useful_pct={:.1} prefetch_wasted={} ram_shadows={} vram_reserved_mib={} gpu_expert_lane_pct={:.1} \
         hot_uploads={} hot_evictions={} spec_dropped_lane_uses={} prefill_vram_retries={} prefill_vram_halvings={} \
         prefill_vram_floor_tiles={} prefill_cpu_fallbacks={} prefill_vram_failures={} prefill_preflight_misses={} \
         prefill_weight_rescues={} prefill_weight_rescued={} prefill_tile_cap={} prefill_vram_mode={} \
         vram_refusals={} ssd_kib_per_token={:.0}",
        gpu_uses as f64 * 100.0 / uses,
        ram_hits as f64 * 100.0 / uses,
        misses as f64 * 100.0 / uses,
        experts1.read_bytes.saturating_sub(experts0.read_bytes) >> 20,
        prefetched,
        prefetch_used,
        if prefetched > 0 { prefetch_used as f64 * 100.0 / prefetched as f64 } else { 0.0 },
        prefetched.saturating_sub(prefetch_used),
        experts1.shadows,
        forward.cuda_stats().map_or(0, |c| c.resident_weight_bytes) >> 20,
        gpu_uses as f64 * 100.0 / (gpu_uses + cpu_lane_uses).max(1) as f64,
        counters.hot_uploads,
        counters.hot_evictions,
        counters.dropped_lane_uses,
        fallback1.retries - fallback0.retries,
        fallback1.halvings - fallback0.halvings,
        fallback1.floor_tiles - fallback0.floor_tiles,
        fallback1.cpu_fallbacks - fallback0.cpu_fallbacks,
        fallback1.failures - fallback0.failures,
        fallback1.preflight_misses - fallback0.preflight_misses,
        rescue1.0 - rescue0.0,
        rescue1.1 - rescue0.1,
        fallback1.tile_cap,
        if fallback1.cpu_fallbacks > fallback0.cpu_fallbacks {
            "cpu"
        } else if fallback1.retries > fallback0.retries || rescue1.0 > rescue0.0 {
            "degraded"
        } else {
            "normal"
        },
        forward.cuda_stats().map_or(0, |c| c.vram_refusals).saturating_sub(refusals0),
        (experts1.read_bytes.saturating_sub(experts0.read_bytes) >> 10) as f64 / generated.max(1) as f64,
    );
    let spec_fields = format!(
        "engine={ENGINE_VERSION} spec={} spec_mode={} spec_len={} spec_passes={} spec_drafted={} spec_accepted={} \
         spec_accept_rate={:.3} spec_tokens_per_pass={:.2} spec_pass_ms={:.1} spec_single_ms={:.1} spec_refused={} \
         spec_lanes={} spec_rollbacks={} spec_union_experts={} spec_lane_experts={} spec_snapshot_mib={} effective_tok_s={:.2}",
        if speculate { "on" } else { "off" },
        spec.config.mode,
        stats.last_k,
        stats.passes,
        stats.drafted,
        stats.accepted,
        if stats.drafted > 0 { stats.accepted as f64 / stats.drafted as f64 } else { 0.0 },
        if stats.passes > 0 { stats.committed_in_passes as f64 / stats.passes as f64 } else { 0.0 },
        if stats.passes > 0 { stats.pass_ms / stats.passes as f64 } else { 0.0 },
        if stats.single_steps > 0 { stats.single_ms / stats.single_steps as f64 } else { 0.0 },
        stats.refused,
        counters.lanes,
        counters.rollbacks,
        counters.cpu_union_experts,
        counters.cpu_lane_experts,
        counters.snapshot_bytes >> 20,
        effective,
    );
    let dflash = forward.dflash_counters().unwrap_or_default();
    let lanes_hist: Vec<String> = stats.by_lanes[2..].iter().map(|n| n.to_string()).collect();
    let accept_hist: Vec<String> = stats.accept_at.iter().map(|n| n.to_string()).collect();
    let spec_fields = format!(
        "{spec_fields} spec_lookup_passes={} spec_lookup_accepted={} spec_dflash_passes={} spec_dflash_accepted={} \
         spec_dflash_draft_ms={:.1} spec_dflash_unused={} spec_probes={} spec_lanes_hist={} spec_accept_at={} dflash={} dflash_vram_mib={} \
         dflash_committed={} dflash_restarts={} {}",
        stats.lookup_passes,
        stats.lookup_accepted,
        stats.dflash_passes,
        stats.dflash_accepted,
        stats.dflash_draft_ms,
        stats.dflash_unused,
        stats.probes,
        lanes_hist.join(","),
        accept_hist.join(","),
        if spec.dflash { "loaded" } else { "off" },
        dflash.vram_bytes >> 20,
        dflash.committed_rows,
        dflash.restarts,
        spec.controller.summary(),
    );
    // Round 10.3: where the speculative time went, per request.
    let plain_ms_tok = if stats.single_steps > 0 { stats.single_ms / stats.single_steps as f64 } else { 0.0 };
    let spec_ms = stats.pass_ms + stats.dflash_draft_ms;
    let spec_ms_tok = if stats.committed_in_passes > 0 { spec_ms / stats.committed_in_passes as f64 } else { 0.0 };
    let spec_fields = format!(
        "{spec_fields} spec_verify_ms_total={:.1} spec_draft_ms_total={:.1} spec_tap_ms_total={:.1} spec_committed={} \
         spec_coverage={:.3} spec_meas_ms_tok={:.1} spec_pred_ms_tok={:.1} spec_plain_ms_tok={:.1} spec_speedup={:.2} \
         spec_draft_overhead_pct={:.1} spec_verify_overhead_pct={:.1} spec_forced_plain={} spec_skipped_drafts={} \
         spec_flips={} spec_rolled_back_tokens={}",
        stats.pass_ms,
        stats.dflash_draft_ms,
        stats.tap_ms,
        stats.committed_in_passes,
        if generated > 0 { stats.committed_in_passes as f64 / generated as f64 } else { 0.0 },
        spec_ms_tok,
        if stats.predicted_tokens > 0.0 { stats.predicted_ms / stats.predicted_tokens } else { 0.0 },
        plain_ms_tok,
        if spec_ms_tok > 0.0 && plain_ms_tok > 0.0 { plain_ms_tok / spec_ms_tok } else { 0.0 },
        if decode_ms > 0 { stats.dflash_draft_ms * 100.0 / decode_ms as f64 } else { 0.0 },
        // Verify time beyond what plain steps would have cost for the same tokens.
        if decode_ms > 0 && plain_ms_tok > 0.0 {
            (stats.pass_ms - stats.committed_in_passes as f64 * plain_ms_tok).max(0.0) * 100.0 / decode_ms as f64
        } else {
            0.0
        },
        stats.forced_plain,
        stats.skipped_drafts,
        stats.flips,
        counters.rolled_back_tokens,
    );
    let diag_fields = diag.finish(number);
    {
        let mut o = out.lock();
        writeln!(o, "{}", reuse.line(history))?;
        // Extra fields come after the ones the bridge parses (all key=value).
        writeln!(
            o,
            "done {reason} prompt={} reused={common} prefill_ms={prefill_ms} generated={generated} decode_ms={decode_ms} sample_ms={:.1} {} {spec_fields} {memory_fields} prefill_mode={} prefill_new={} rewind={rewound} restore_ms={restore_ms:.1} checkpoint_ms={checkpoint_ms:.1} incremental_limit={} {} prompt_ckpt_at={}{diag_fields}",
            ids.len(),
            sample_ns as f64 * 1e-6,
            meter.summary(),
            pf.mode(incremental),
            ids.len() - common,
            reuse.incremental_limit(),
            pf.fields(),
            boundary.unwrap_or(0),
        )?;
        o.flush()?;
    }
    // Latency round: the reply ended with `<|im_end|>`; the bridge will send
    // `<|im_end|>\n` as the start of the next prompt. Feed both now (two
    // single steps, ~0.1 s, while the client is still reading the answer)
    // so the next request starts on a turn boundary it can checkpoint.
    // Nothing is printed: a failure only resets the sequence. Not after a
    // one-token request: the bridge uses those to read a prompt (system
    // checkpoint, warm-up probe) and keeps the prompt alone as the sequence.
    if reuse.commit_stop && max_new > 1 && reason == "stop" && stop_token == IM_END && !cancelled() {
        let commit = [IM_END, NEWLINE];
        let mut fed = 0;
        let result = commit.iter().try_for_each(|&token| {
            forward.advance(token)?;
            fed += 1;
            Ok::<(), io::Error>(())
        });
        history.extend_from_slice(&commit[..fed]);
        history_keys.extend(std::iter::repeat(0).take(fed));
        if let Err(error) = result {
            eprintln!("turn commit failed, sequence reset: {error}");
            forward.reset();
            history.clear();
            history_keys.clear();
            reuse.clear();
        }
    }
    Ok(())
}

/// Tokens the sequence may hold (the `<context-tokens>` argument).
fn forward_limit(forward: &Forward<'_>) -> usize {
    forward.context_limit()
}

/// Temperature sampling over the top 40 tokens with nucleus 0.95; 0 = greedy.
fn sample(logits: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    if temperature <= 0.01 {
        return best as u32;
    }
    let top = top_k(logits, 40);
    let max = top[0].1;
    let mut weights: Vec<f32> = top.iter().map(|&(_, l)| ((l - max) / temperature).exp()).collect();
    let total: f32 = weights.iter().sum();
    let mut kept = 0.0;
    let mut cut = weights.len();
    for (i, w) in weights.iter_mut().enumerate() {
        *w /= total;
        kept += *w;
        if kept >= 0.95 {
            cut = i + 1;
            break;
        }
    }
    let kept_total: f32 = weights[..cut].iter().sum();
    let mut target = rng.next() * kept_total;
    for i in 0..cut {
        target -= weights[i];
        if target <= 0.0 {
            return top[i].0 as u32;
        }
    }
    top[0].0 as u32
}

/// The `k` largest logits, largest first (ties: lower token id first), in
/// one pass with a small sorted buffer instead of collecting and partially
/// sorting all ~248k (index, logit) pairs every token.
fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let k = k.min(logits.len()).max(1);
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    // Smallest kept logit; anything not above it cannot enter once full.
    let mut floor = f32::NEG_INFINITY;
    for (index, &logit) in logits.iter().enumerate() {
        if top.len() == k && logit.total_cmp(&floor).is_le() {
            continue;
        }
        // Insert keeping descending order; equal logits keep index order.
        let at = top.partition_point(|&(_, v)| v.total_cmp(&logit).is_ge());
        top.insert(at, (index, logit));
        if top.len() > k {
            top.pop();
        }
        if top.len() == k {
            floor = top[k - 1].1;
        }
    }
    top
}

struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self(seed | 1)
    }

    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// `media <key> <frames> <width> <height> <file.rgb>` -> (key, tokens).
fn encode_media(
    args: &str,
    model_path: &str,
    vision: &mut Option<Vision>,
    media: &mut MediaStore,
) -> io::Result<(String, usize)> {
    let mut parts = args.splitn(5, ' ');
    let bad = || io::Error::other("expected: media <key> <frames> <width> <height> <file.rgb>");
    let key = parts.next().ok_or_else(bad)?.to_string();
    let frames: usize = parts.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let w: usize = parts.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let h: usize = parts.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let path = parts.next().ok_or_else(bad)?.trim();
    if key.is_empty() || key.contains(char::is_whitespace) {
        return Err(bad());
    }
    if let Some(m) = media.items.get(&key) {
        return Ok((key, m.nx * m.ny));
    }
    let bytes = std::fs::read(path)?;
    if !(1..=2).contains(&frames) || bytes.len() != frames * w * h * 3 {
        return Err(io::Error::other("file size does not match frames x width x height x 3"));
    }
    if vision.is_none() {
        let mm = mmproj_path(model_path).ok_or_else(|| io::Error::other("no mmproj-*.gguf next to the model"))?;
        *vision = Some(Vision::load(mm)?);
    }
    let frame = w * h * 3;
    let slices: Vec<&[u8]> = bytes.chunks_exact(frame).collect();
    let (rows, nx, ny) = vision.as_ref().expect("loaded above").encode(&slices, w, h)?;
    let tokens = nx * ny;
    media.handle(&key);
    media.insert(key.clone(), Media { rows, nx, ny });
    Ok((key, tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_boundary_finds_the_last_turn_end() {
        // [sys ... <|im_end|> \n] [user ... <|im_end|> \n] <|im_start|> assistant \n <think>
        let mut ids: Vec<u32> = (0..300).collect();
        ids.extend([IM_END, NEWLINE]);
        ids.extend(1000..1400);
        ids.extend([IM_END, NEWLINE]);
        let b = ids.len();
        ids.extend([248_045, 74_455, NEWLINE, 248_068]);
        let keys = vec![0u32; ids.len()];
        assert_eq!(prompt_boundary(&ids, &keys, 0, 1, 256), Some(b));
        // Too close to what is already cached: not worth a checkpoint.
        assert_eq!(prompt_boundary(&ids, &keys, b - 10, 256, 256), None);
        // Already cached up to (or past) the boundary.
        assert_eq!(prompt_boundary(&ids, &keys, b, 1, 1), None);
        // Before the minimum position.
        assert_eq!(prompt_boundary(&ids, &keys, 0, 1, b + 1), None);
        // A picture token in place of the newline is not a boundary.
        let mut pic = keys.clone();
        pic[b - 1] = 3;
        assert_eq!(prompt_boundary(&ids, &pic, 0, 1, 1), Some(302));
        // No boundary at all.
        let plain: Vec<u32> = (0..50).collect();
        assert_eq!(prompt_boundary(&plain, &vec![0; 50], 0, 1, 1), None);
    }

    #[test]
    fn load_arguments_with_and_without_a_point() {
        assert_eq!(split_load_args("C:\\s\\a.state"), ("C:\\s\\a.state", None));
        assert_eq!(split_load_args("C:\\s\\a.state 40543"), ("C:\\s\\a.state", Some(40543)));
        assert_eq!(split_load_args("C:\\my states\\a.state 7"), ("C:\\my states\\a.state", Some(7)));
        assert_eq!(split_load_args("C:\\my states\\a.state"), ("C:\\my states\\a.state", None));
        assert_eq!(point_list([1usize, 20, 300].into_iter()), "1,20,300");
        assert_eq!(point_list(std::iter::empty()), "-");
    }

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut state = 0x1234_5678_9abc_def1_u64;
        let logits: Vec<f32> = (0..50_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 40.0
            })
            .collect();
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        assert_eq!(top_k(&logits, 40), all[..40].to_vec());
    }
}
