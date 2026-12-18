//! Times the vision encoder: `vision_probe <mmproj.gguf> <frame.rgb> <w> <h> [out.f32]`.
use nova_engine::vision::Vision;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let started = Instant::now();
    let vision = Vision::load(&args[0])?;
    println!("loaded in {} ms", started.elapsed().as_millis());
    let rgb = std::fs::read(&args[1])?;
    let (w, h): (usize, usize) = (args[2].parse()?, args[3].parse()?);
    let started = Instant::now();
    let (rows, nx, ny) = vision.encode(&[&rgb], w, h)?;
    let ms = started.elapsed().as_millis();
    let mean = rows.iter().map(|v| *v as f64).sum::<f64>() / rows.len() as f64;
    let rms = (rows.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rows.len() as f64).sqrt();
    println!("grid {nx}x{ny} = {} tokens in {ms} ms; mean {mean:.4} rms {rms:.4}", nx * ny);
    println!("first row: {:?}", &rows[..6]);
    if let Some(out) = args.get(4) {
        let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes)?;
    }
    Ok(())
}
