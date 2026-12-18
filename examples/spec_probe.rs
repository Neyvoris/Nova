//! Measures the pieces of speculative decoding: 8 single decode steps vs one
//! 8-token batched pass, and the cost of an in-memory state save/restore.
use nova_engine::{gguf::ModelFile, qwen4::Forward};
use std::{env, fs, time::Instant};

fn ids(p: &str) -> Vec<u32> {
    fs::read_to_string(p).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = env::args().skip(1).collect();
    let prompt = ids(&a[1]);
    let decode = ids(&a[2]);
    let model = ModelFile::open(&a[0])?;
    let mut options = nova_engine::qwen4::CudaOptions::default();
    if let Some(mib) = env::var("NOVA_CUDA_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
        options.weight_budget_bytes = mib * 1024 * 1024;
    }
    let mut f = Forward::with_cuda(&model, prompt.len() + 400, 512 << 20, options)?;
    let mut logits = vec![0.0; f.vocab_size()];
    let (&last, prefix) = prompt.split_last().unwrap();
    f.advance_prompt(prefix)?;
    f.forward_token(last, &mut logits)?;
    // warm decode
    for &t in &decode[..24] { f.forward_token(t, &mut logits)?; }
    for round in 0..5 {
        let chunk = &decode[24 + round * 8..32 + round * 8];
        let t = Instant::now();
        let mut snap = Vec::with_capacity(256 << 20);
        f.save_state(&mut snap)?;
        let save = t.elapsed();
        let t = Instant::now();
        for &tok in chunk { f.forward_token(tok, &mut logits)?; }
        let single = t.elapsed();
        let t = Instant::now();
        f.load_state(&mut snap.as_slice())?;
        let load = t.elapsed();
        let t = Instant::now();
        f.advance_prompt(chunk)?;
        let batch = t.elapsed();
        println!("round {round}: snapshot {} MB save {:?} load {:?} | 8 single {:?} | 8 batched {:?}",
            snap.len() >> 20, save, load, single, batch);
    }
    Ok(())
}
