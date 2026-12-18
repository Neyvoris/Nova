use nova_engine::{gguf::ModelFile, profile, qwen4::Forward};
use std::{
    env, fs, io,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const USAGE: &str =
    "long_context <model.gguf> <prompt.ids> <decode.ids> <rounds> <ram-weight-cache-MiB>";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(class) = nova_engine::telemetry::raise_priority() {
        eprintln!("process priority: {class}");
    }
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let [model_path, prompt_path, decode_path, rounds, cache_mib] = args.as_slice() else {
        return Err(invalid(USAGE).into());
    };
    let rounds = rounds.to_string_lossy().parse::<usize>()?;
    let keep_prefix = env::var("NOVA_BENCH_KEEP_PREFIX").is_ok_and(|value| value == "1");
    let cache_bytes = cache_mib
        .to_string_lossy()
        .parse::<usize>()?
        .checked_mul(1024 * 1024)
        .ok_or_else(|| invalid("RAM weight cache size overflow"))?;
    if rounds == 0 {
        return Err(invalid("rounds must be at least one").into());
    }
    if keep_prefix && rounds != 1 {
        return Err(invalid("keeping the prompt requires exactly one round").into());
    }
    let prompt = read_ids(Path::new(prompt_path))?;
    let decode = read_ids(Path::new(decode_path))?;
    let (&last, prefix) = prompt.split_last().expect("validated non-empty");
    let model = ModelFile::open(model_path)?;
    let context = prompt.len() + decode.len();
    #[cfg(feature = "cuda")]
    let mut forward = {
        // NOVA_CUDA_BUDGET_MIB overrides the default 5120 MiB VRAM weight budget.
        let mut options = nova_engine::qwen4::CudaOptions::default();
        if let Some(mib) = env::var("NOVA_CUDA_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
            options.weight_budget_bytes = mib * 1024 * 1024;
        }
        Forward::with_cuda(&model, context, cache_bytes, options)?
    };
    #[cfg(not(feature = "cuda"))]
    let mut forward = Forward::new(&model, context, cache_bytes)?;
    let mut logits = vec![0.0; forward.vocab_size()];
    let dump_dir = env::var_os("NOVA_BENCH_LOGITS_DIR").map(PathBuf::from);

    println!(
        "pid={} cuda={} parallel_attention={} parallel_output={} grouped_prefill={} prefill_batch={} threads={} context={} prompt={} decode={} ram_weight_cache_bytes={}",
        std::process::id(), cfg!(feature = "cuda"),
        env::var("NOVA_PARALLEL_ATTENTION").is_ok_and(|v| v == "1"),
        env::var("NOVA_PARALLEL_OUTPUT").is_ok_and(|v| v == "1"),
        env::var("NOVA_GROUPED_PREFILL").is_ok_and(|v| v == "1"),
        forward.prompt_batch_size(), forward.threads(), context, prompt.len(), decode.len(), cache_bytes,
    );
    // NOVA_BENCH_WARMUP=<n>: like the chat server's start, feed the first n
    // prompt tokens and two decode steps, then reset. Dense weights then load
    // before the first big prompt tile needs its VRAM scratch.
    if let Some(n) = env::var("NOVA_BENCH_WARMUP").ok().and_then(|v| v.parse::<usize>().ok()) {
        let n = n.clamp(2, prefix.len());
        let started = std::time::Instant::now();
        forward.advance_prompt(&prefix[..n - 1])?;
        forward.forward_token(prefix[n - 1], &mut logits)?;
        forward.forward_token(prefix[n], &mut logits)?;
        forward.forward_token(prefix[n + 1], &mut logits)?;
        forward.reset();
        println!("warmup tokens={n} seconds={:.1}", started.elapsed().as_secs_f64());
    }
    for round in 1..=rounds {
        if round > 1 {
            forward.reset();
        }
        #[cfg(feature = "cuda")]
        if forward.cuda_stats().is_none() {
            return Err(io::Error::other("CUDA backend lost between rounds").into());
        }
        // NOVA_BENCH_STATE=<file>: restore the sequence after the prompt prefix
        // from a snapshot instead of prefilling it (identical KV/DeltaNet state
        // for every run, and minutes faster). Written on the first run.
        let state = env::var_os("NOVA_BENCH_STATE").map(PathBuf::from);
        match &state {
            Some(path) if path.exists() => {
                let started = Instant::now();
                let mut file = io::BufReader::with_capacity(8 << 20, fs::File::open(path)?);
                forward.load_state(&mut file)?;
                if forward.position() != prefix.len() {
                    return Err(invalid("saved state does not match this prompt").into());
                }
                println!("round={round} state_loaded position={} seconds={:.2}", forward.position(), started.elapsed().as_secs_f64());
            }
            _ => {
                run_phase(&mut forward, round, "prefill", prefix, None)?;
                if let Some(path) = &state {
                    let temp = path.with_extension("tmp");
                    {
                        let mut file = io::BufWriter::with_capacity(8 << 20, fs::File::create(&temp)?);
                        forward.save_state(&mut file)?;
                        file.flush()?;
                    }
                    fs::rename(&temp, path)?;
                    println!("round={round} state_saved {}", path.display());
                }
            }
        }
        run_phase(
            &mut forward,
            round,
            "first_logits",
            &[last],
            Some(&mut logits),
        )?;
        if keep_prefix {
            hold_prefix(&mut forward, &mut logits, context)?;
            return Ok(());
        }
        run_phase(&mut forward, round, "decode", &decode, Some(&mut logits))?;
        let fingerprint = logits.iter().fold(0xcbf29ce484222325_u64, |hash, logit| {
            (hash ^ u64::from(logit.to_bits())).wrapping_mul(0x100000001b3)
        });
        let next_id = best_token(&logits);
        println!("round={round} final_logits_fingerprint={fingerprint:016x} next_id={next_id}");
        if let Some(dir) = &dump_dir {
            let mut file =
                io::BufWriter::new(fs::File::create(dir.join(format!("logits-{round}.f32le")))?);
            for value in &logits {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
        }
    }
    Ok(())
}

fn hold_prefix(forward: &mut Forward<'_>, logits: &mut [f32], limit: usize) -> io::Result<()> {
    println!("status=ready position={} limit={limit}", forward.position());
    io::stdout().flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let line = line.trim();
        if line == "quit" {
            break;
        }
        let tokens = line
            .split_whitespace()
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>();
        let Ok(tokens) = tokens else {
            eprintln!("send a line of whitespace-separated token IDs");
            continue;
        };
        if tokens.is_empty()
            || tokens.len() > limit - forward.position()
            || tokens
                .iter()
                .any(|&token| token as usize >= forward.vocab_size())
        {
            eprintln!(
                "tokens are empty, exceed the remaining context, or are outside the vocabulary"
            );
            continue;
        }
        run_phase(forward, 1, "continuation", &tokens, Some(logits))?;
        let next_id = best_token(logits);
        println!(
            "status=ready position={} next_id={next_id}",
            forward.position()
        );
        io::stdout().flush()?;
    }
    Ok(())
}

fn best_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(a_id, a), (b_id, b)| a.total_cmp(b).then_with(|| b_id.cmp(a_id)))
        .expect("validated non-empty vocabulary")
        .0
}

fn read_ids(path: &Path) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let ids = fs::read_to_string(path)?
        .trim_start_matches('\u{feff}')
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?;
    if ids.is_empty() {
        return Err(invalid(format!("empty token ID file: {}", path.display())).into());
    }
    Ok(ids)
}

fn run_phase(
    forward: &mut Forward<'_>,
    round: usize,
    phase: &str,
    tokens: &[u32],
    mut logits: Option<&mut [f32]>,
) -> io::Result<()> {
    let weight_before = forward.weight_cache_counters();
    let experts_before = forward.expert_stats();
    let grouped_before = forward.grouped_prefill_counts();
    #[cfg(feature = "cuda")]
    let cuda_before = forward.cuda_stats();
    let mut ms = Vec::with_capacity(tokens.len());
    profile::reset();
    let start_utc_ms = utc_ms();
    let started = Instant::now();
    // NOVA_BENCH_TILE=<n> (decode phase only): feed the decode tokens as
    // n-token prompt tiles without logits, to measure small-batch cost.
    let bench_tile = env::var("NOVA_BENCH_TILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 2 && phase == "decode");
    if bench_tile.is_some() {
        logits = None;
    }
    let batch = if let Some(n) = bench_tile {
        n
    } else if logits.is_none() {
        forward.prompt_batch_size()
    } else {
        1
    };
    let mut consumed = 0;
    let mut meter = nova_engine::telemetry::TokenMeter::new(phase);
    meter.start(forward.telemetry_counters());
    let memory_before = nova_engine::telemetry::process_memory();
    for tile in tokens.chunks(batch) {
        let start = Instant::now();
        if let Some(logits) = logits.as_deref_mut() {
            forward.forward_token(tile[0], logits)?;
            meter.token(forward.telemetry_counters(), forward.position());
        } else {
            forward.advance_prompt(tile)?;
        }
        let ms_per_token = start.elapsed().as_secs_f64() * 1000.0 / tile.len() as f64;
        ms.extend(std::iter::repeat_n(ms_per_token, tile.len()));
        consumed += tile.len();
        if consumed % 128 == 0 {
            eprintln!(
                "round={round} phase={phase} completed={}/{} elapsed_s={:.1}",
                consumed,
                tokens.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    let end_utc_ms = utc_ms();
    ms.sort_unstable_by(f64::total_cmp);
    let percentile = |p: usize| {
        if ms.is_empty() {
            "NA".to_owned()
        } else {
            format!("{:.3}", ms[(p * ms.len()).div_ceil(100) - 1])
        }
    };
    let experts_after = forward.expert_stats();
    let grouped_after = forward.grouped_prefill_counts();
    let (kv_used, kv_reserved) = forward.attention_cache_bytes();
    let tokens_per_second = tokens.len() as f64 / elapsed;
    let weight_misses = weight_before
        .zip(forward.weight_cache_counters())
        .map_or_else(
            || "NA".to_owned(),
            |(before, after)| (after.misses - before.misses).to_string(),
        );
    println!(
        "round={round} phase={phase} start_utc_ms={start_utc_ms} end_utc_ms={end_utc_ms} \
         position={} tokens={} seconds={elapsed:.6} tokens_per_second={tokens_per_second:.3} \
         p50_ms={} p95_ms={} latency_batch={batch} weight_misses={weight_misses} \
         expert_hits={} expert_misses={} expert_read_bytes={} \
         expert_capacity={} expert_resident={} kv_used_bytes={kv_used} kv_reserved_bytes={kv_reserved} output_ram_bytes={}",
        forward.position(), tokens.len(), percentile(50), percentile(95),
        experts_after.hits - experts_before.hits,
        experts_after.misses - experts_before.misses,
        experts_after.read_bytes - experts_before.read_bytes,
        experts_after.capacity_experts, experts_after.resident_experts,
        forward.output_ram_bytes(),
    );
    if grouped_after != grouped_before {
        println!(
            "round={round} phase={phase} routed_evaluations={} grouped_acquisitions={}",
            grouped_after.0 - grouped_before.0,
            grouped_after.1 - grouped_before.1,
        );
    }
    #[cfg(feature = "cuda")]
    if let Some((before, after)) = cuda_before.zip(forward.cuda_stats()) {
        println!(
            "round={round} phase={phase} vram_weight_bytes={} vram_weight_budget={} \
             routed_gpu_matrix_hits={} routed_gpu_matrix_promotions={} \
             attention_gpu_calls={} attention_fallbacks={} attention_workspace_bytes={}",
            after.resident_weight_bytes,
            after.weight_budget_bytes,
            after.routed_hits - before.routed_hits,
            after.routed_promotions - before.routed_promotions,
            after.attention_gpu_calls - before.attention_gpu_calls,
            after.attention_fallbacks - before.attention_fallbacks,
            after.attention_workspace_bytes,
        );
    }
    let memory_after = nova_engine::telemetry::process_memory();
    println!(
        "round={round} phase={phase} latency {} prefetched={} prefetch_used={} blocking_waits={} promoted_prefetches={} \
         max_queue_jobs={} parked_slots={} working_set_mb={} private_mb={} free_ram_mb={} process_page_faults={}",
        if logits.is_some() { meter.summary() } else { "NA".to_owned() },
        experts_after.prefetched - experts_before.prefetched,
        experts_after.prefetch_used - experts_before.prefetch_used,
        experts_after.blocking_waits - experts_before.blocking_waits,
        experts_after.promoted_prefetches - experts_before.promoted_prefetches,
        experts_after.max_queue_jobs,
        experts_after.parked_slots,
        memory_after.working_set >> 20,
        memory_after.private_bytes >> 20,
        nova_engine::telemetry::available_memory().map_or(-1, |b| (b >> 20) as i64),
        memory_after.page_faults - memory_before.page_faults,
    );
    #[cfg(feature = "cuda")]
    if let Some(stats) = forward.cuda_stats() {
        println!(
            "round={round} phase={phase} gpu_cache routed_matrices={} complete_experts={} incomplete_matrices={} \
             incomplete_mb={:.0} spare_buffers={} evicted_experts={} partial_uploads={} slab_reserved_mb={} slab_used_mb={}",
            stats.routed_matrices,
            stats.complete_experts,
            stats.incomplete_matrices,
            stats.incomplete_matrices as f64 * 1.0625,
            stats.spare_buffers,
            stats.evicted_experts,
            stats.partial_uploads,
            stats.slab_reserved_bytes >> 20,
            stats.slab_used_bytes >> 20,
        );
    }
    print!("round={round} phase={phase} profile_seconds");
    for (name, seconds) in profile::snapshot() {
        print!(" {name}={seconds:.6}");
    }
    println!();
    Ok(())
}

fn utc_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
