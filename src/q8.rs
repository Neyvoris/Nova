use std::io;

pub const BLOCK_ELEMS: usize = 32;
pub const BLOCK_BYTES: usize = 34;
pub(crate) const GGML_TYPE: u32 = 8;

fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let frac = u32::from(bits & 1023);
    match exponent {
        0 => {
            let value = (frac as f32) * f32::from_bits(103 << 23);
            if sign == 0 {
                value
            } else {
                -value
            }
        }
        31 => f32::from_bits(sign | 0x7f800000 | (frac << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (frac << 13)),
    }
}

fn blocks(bytes: &[u8], elems: usize) -> io::Result<()> {
    if bytes.len() % BLOCK_BYTES != 0 || bytes.len() / BLOCK_BYTES * BLOCK_ELEMS != elems {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "fractional or mismatched Q8_0 block",
        ));
    }
    Ok(())
}

pub(crate) fn row_bytes(width: usize) -> io::Result<usize> {
    if width == 0 || width % BLOCK_ELEMS != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid Q8_0 row width",
        ));
    }
    (width / BLOCK_ELEMS)
        .checked_mul(BLOCK_BYTES)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Q8_0 row size overflow"))
}

// GGUF Q8_0 stores a little-endian FP16 scale then 32 signed integer weights.
pub fn decode(bytes: &[u8], out: &mut [f32]) -> io::Result<()> {
    blocks(bytes, out.len())?;
    for (block, row) in bytes
        .chunks_exact(BLOCK_BYTES)
        .zip(out.chunks_exact_mut(BLOCK_ELEMS))
    {
        let scale = half(u16::from_le_bytes([block[0], block[1]]));
        for (dst, q) in row.iter_mut().zip(&block[2..]) {
            *dst = f32::from(*q as i8) * scale;
        }
    }
    Ok(())
}

pub fn dot(bytes: &[u8], activations: &[f32]) -> io::Result<f32> {
    blocks(bytes, activations.len())?;
    Ok(dot_scalar(bytes, activations))
}

fn dot_scalar(bytes: &[u8], activations: &[f32]) -> f32 {
    let mut result = 0.0;
    for (block, a) in bytes
        .chunks_exact(BLOCK_BYTES)
        .zip(activations.chunks_exact(BLOCK_ELEMS))
    {
        let scale = half(u16::from_le_bytes([block[0], block[1]]));
        let inner: f32 = block[2..]
            .iter()
            .zip(a)
            .map(|(q, v)| f32::from(*q as i8) * *v)
            .sum();
        result += inner * scale;
    }
    result
}

/// Multiply contiguous Q8_0 weight rows by a shared vector, into caller-owned output.
pub fn dot_rows(bytes: &[u8], activations: &[f32], out: &mut [f32]) -> io::Result<()> {
    let stride = row_bytes(activations.len())?;
    if stride.checked_mul(out.len()) != Some(bytes.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Q8_0 batch size mismatch",
        ));
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available and the validated rows have exactly one weight per activation.
        unsafe { dot_rows_avx2(bytes, activations, out, stride) };
        return Ok(());
    }
    for (row, value) in bytes.chunks_exact(stride).zip(out) {
        *value = dot_scalar(row, activations);
    }
    Ok(())
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_rows_avx2(bytes: &[u8], activations: &[f32], out: &mut [f32], stride: usize) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    for (row, value) in bytes.chunks_exact(stride).zip(out) {
        let mut result = 0.0;
        for (block, a) in row
            .chunks_exact(BLOCK_BYTES)
            .zip(activations.chunks_exact(BLOCK_ELEMS))
        {
            let scale = half(u16::from_le_bytes([block[0], block[1]]));
            let mut inner = -0.0_f32;
            for (q, v) in block[2..].chunks_exact(8).zip(a.chunks_exact(8)) {
                let mut products = [0.0; 8];
                // SAFETY: each load accesses exactly one complete, possibly unaligned chunk.
                // The store writes eight f32s into the local array.
                unsafe {
                    let weights = _mm_loadl_epi64(q.as_ptr().cast());
                    let weights = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(weights));
                    let values = _mm256_loadu_ps(v.as_ptr());
                    _mm256_storeu_ps(products.as_mut_ptr(), _mm256_mul_ps(weights, values));
                }
                // Match Iterator::sum for f32, including the initial negative zero.
                // Horizontal reduction or FMA would change rounding.
                for product in products {
                    inner += product;
                }
            }
            result += inner * scale;
        }
        *value = result;
    }
}

/// True when the FMA kernels below can run on this CPU.
pub(crate) fn has_fast_kernels() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dot product of one Q8_0 row with `blocks * 32` activations.
///
/// Uses fused multiply-add, so rounding differs slightly from `dot`.
///
/// # Safety
/// `row` must point to `blocks * BLOCK_BYTES` readable bytes and `x` to
/// `blocks * BLOCK_ELEMS` floats. When `fast` is true the CPU must support
/// AVX2, FMA and F16C (see `has_fast_kernels`).
#[inline]
pub(crate) unsafe fn dot_row_raw(fast: bool, row: *const u8, x: *const f32, blocks: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if fast {
        return unsafe { dot_row_fma(row, x, blocks) };
    }
    let _ = fast;
    let bytes = unsafe { std::slice::from_raw_parts(row, blocks * BLOCK_BYTES) };
    let xs = unsafe { std::slice::from_raw_parts(x, blocks * BLOCK_ELEMS) };
    dot_scalar(bytes, xs)
}

/// Round 9: one Q8_0 row against several activation vectors (lanes of a
/// speculative verify batch). Each `out[i]` is bit-identical to
/// `dot_row_raw(fast, row, xs[i], blocks)`: the per-lane operation sequence is
/// the same; only the weight decode is shared between lanes, so the row is
/// read from memory once for all of them.
///
/// # Safety
/// As `dot_row_raw`, for every pointer in `xs`; `out.len() >= xs.len()`.
#[inline]
pub(crate) unsafe fn dot_row_raw_lanes(
    fast: bool,
    row: *const u8,
    xs: &[*const f32],
    blocks: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if fast {
        let mut at = 0;
        while at < xs.len() {
            let left = xs.len() - at;
            unsafe {
                match left {
                    1 => out[at] = dot_row_fma(row, xs[at], blocks),
                    2 => out[at..at + 2].copy_from_slice(&dot_row_fma_n::<2>(row, [xs[at], xs[at + 1]], blocks)),
                    3 => out[at..at + 3]
                        .copy_from_slice(&dot_row_fma_n::<3>(row, [xs[at], xs[at + 1], xs[at + 2]], blocks)),
                    _ => out[at..at + 4].copy_from_slice(&dot_row_fma_n::<4>(
                        row,
                        [xs[at], xs[at + 1], xs[at + 2], xs[at + 3]],
                        blocks,
                    )),
                }
            }
            at += left.min(4);
        }
        return;
    }
    for (&x, value) in xs.iter().zip(out.iter_mut()) {
        *value = unsafe { dot_row_raw(fast, row, x, blocks) };
    }
}

/// Multiply contiguous Q8_0 rows with FMA kernels (rounding differs from `dot_rows`).
pub(crate) fn dot_rows_fast(bytes: &[u8], activations: &[f32], out: &mut [f32]) -> io::Result<()> {
    let stride = row_bytes(activations.len())?;
    if stride.checked_mul(out.len()) != Some(bytes.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Q8_0 batch size mismatch",
        ));
    }
    dot_valid_rows(bytes, activations, out, stride, has_fast_kernels());
    Ok(())
}

fn dot_valid_rows(
    bytes: &[u8],
    activations: &[f32],
    out: &mut [f32],
    stride: usize,
    fast: bool,
) {
    let blocks = activations.len() / BLOCK_ELEMS;
    for (row, value) in bytes.chunks_exact(stride).zip(out) {
        // SAFETY: each row holds exactly `blocks` blocks, matching the activations.
        *value = unsafe { dot_row_raw(fast, row.as_ptr(), activations.as_ptr(), blocks) };
    }
}

pub(crate) fn dot_rows_fast_parallel(
    pool: &crate::pool::Pool,
    bytes: &[u8],
    activations: &[f32],
    out: &mut [f32],
) -> io::Result<()> {
    let stride = row_bytes(activations.len())?;
    let rows = out.len();
    if stride.checked_mul(rows) != Some(bytes.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Q8_0 batch size mismatch",
        ));
    }
    let fast = has_fast_kernels();
    let group = rows.div_ceil(pool.threads()).max(32);
    if rows <= group {
        dot_valid_rows(bytes, activations, out, stride, fast);
        return Ok(());
    }
    let target = crate::pool::SyncPtr(out.as_mut_ptr());
    pool.run(rows.div_ceil(group), &|task, _| {
        let start = task * group;
        let end = (start + group).min(rows);
        // SAFETY: tasks write disjoint rows and run joins them before returning.
        let output = unsafe { std::slice::from_raw_parts_mut(target.get().add(start), end - start) };
        dot_valid_rows(
            &bytes[start * stride..end * stride],
            activations,
            output,
            stride,
            fast,
        );
    });
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_fma(row: *const u8, x: *const f32, blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        #[inline(always)]
        unsafe fn block(blk: *const u8, xs: *const f32) -> (__m256, __m256) {
            unsafe {
                let bits = std::ptr::read_unaligned(blk.cast::<u16>());
                let scale = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    i32::from(bits),
                ))));
                let q = _mm256_loadu_si256(blk.add(2).cast());
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256::<1>(q);
                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
                let mut s = _mm256_mul_ps(q0, _mm256_loadu_ps(xs));
                s = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xs.add(8)), s);
                s = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xs.add(16)), s);
                s = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xs.add(24)), s);
                (s, scale)
            }
        }
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut b = 0;
        while b + 1 < blocks {
            let (s0, d0) = block(row.add(b * BLOCK_BYTES), x.add(b * BLOCK_ELEMS));
            let (s1, d1) = block(row.add((b + 1) * BLOCK_BYTES), x.add((b + 1) * BLOCK_ELEMS));
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
            acc1 = _mm256_fmadd_ps(s1, d1, acc1);
            b += 2;
        }
        if b < blocks {
            let (s0, d0) = block(row.add(b * BLOCK_BYTES), x.add(b * BLOCK_ELEMS));
            acc0 = _mm256_fmadd_ps(s0, d0, acc0);
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        let v = _mm_add_ss(v, _mm_shuffle_ps::<1>(v, v));
        _mm_cvtss_f32(v)
    }
}

/// `N` lanes of `dot_row_fma` sharing the weight decode. Per lane: the same
/// `mul, fmadd x3` block sum, the same even/odd accumulators and the same
/// final reduction, so every result equals `dot_row_fma(row, xs[i], blocks)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row_fma_n<const N: usize>(row: *const u8, xs: [*const f32; N], blocks: usize) -> [f32; N] {
    use std::arch::x86_64::*;
    unsafe {
        #[inline(always)]
        unsafe fn decode(blk: *const u8) -> ([__m256; 4], __m256) {
            unsafe {
                let bits = std::ptr::read_unaligned(blk.cast::<u16>());
                let scale = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)))));
                let q = _mm256_loadu_si256(blk.add(2).cast());
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256::<1>(q);
                (
                    [
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
                    ],
                    scale,
                )
            }
        }
        #[inline(always)]
        unsafe fn lane_sum(q: &[__m256; 4], xs: *const f32) -> __m256 {
            unsafe {
                let mut s = _mm256_mul_ps(q[0], _mm256_loadu_ps(xs));
                s = _mm256_fmadd_ps(q[1], _mm256_loadu_ps(xs.add(8)), s);
                s = _mm256_fmadd_ps(q[2], _mm256_loadu_ps(xs.add(16)), s);
                _mm256_fmadd_ps(q[3], _mm256_loadu_ps(xs.add(24)), s)
            }
        }
        let mut acc0 = [_mm256_setzero_ps(); N];
        let mut acc1 = [_mm256_setzero_ps(); N];
        let mut b = 0;
        while b + 1 < blocks {
            let (q0, d0) = decode(row.add(b * BLOCK_BYTES));
            let (q1, d1) = decode(row.add((b + 1) * BLOCK_BYTES));
            for lane in 0..N {
                let s0 = lane_sum(&q0, xs[lane].add(b * BLOCK_ELEMS));
                let s1 = lane_sum(&q1, xs[lane].add((b + 1) * BLOCK_ELEMS));
                acc0[lane] = _mm256_fmadd_ps(s0, d0, acc0[lane]);
                acc1[lane] = _mm256_fmadd_ps(s1, d1, acc1[lane]);
            }
            b += 2;
        }
        if b < blocks {
            let (q0, d0) = decode(row.add(b * BLOCK_BYTES));
            for lane in 0..N {
                let s0 = lane_sum(&q0, xs[lane].add(b * BLOCK_ELEMS));
                acc0[lane] = _mm256_fmadd_ps(s0, d0, acc0[lane]);
            }
        }
        let mut out = [0.0; N];
        for lane in 0..N {
            let acc = _mm256_add_ps(acc0[lane], acc1[lane]);
            let v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
            let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            let v = _mm_add_ss(v, _mm_shuffle_ps::<1>(v, v));
            out[lane] = _mm_cvtss_f32(v);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn lane_dots_match_single_dots_bit_for_bit() {
        if !has_fast_kernels() {
            return;
        }
        let width = 2048;
        let row = synthetic_weights(width, 1);
        let xs: Vec<Vec<f32>> = (0..7)
            .map(|lane| (0..width).map(|i| ((i * 31 + lane * 17) % 97) as f32 * 0.013 - 0.6).collect())
            .collect();
        let ptrs: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
        let mut out = vec![0.0; xs.len()];
        unsafe { dot_row_raw_lanes(true, row.as_ptr(), &ptrs, width / BLOCK_ELEMS, &mut out) };
        for (x, value) in xs.iter().zip(&out) {
            let single = unsafe { dot_row_raw(true, row.as_ptr(), x.as_ptr(), width / BLOCK_ELEMS) };
            assert_eq!(single.to_bits(), value.to_bits());
        }
    }

    #[test]
    fn signed_and_subnormal() {
        let mut block = [0; BLOCK_BYTES];
        block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
        block[2] = 128;
        block[3] = 127;
        let mut out = [0.; BLOCK_ELEMS];
        decode(&block, &mut out).unwrap();
        assert_eq!((out[0], out[1]), (-64., 63.5));
        assert_eq!(dot(&block, &[1.; BLOCK_ELEMS]).unwrap(), -0.5);
        assert_eq!(half(1), 2_f32.powi(-24));
        assert!(decode(&block[..33], &mut out).is_err());
    }

    #[test]
    fn dot_rows_preserves_scalar_rounding_and_row_boundaries() {
        const WIDTH: usize = BLOCK_ELEMS * 2;
        let mut storage = [0; 1 + 3 * 2 * BLOCK_BYTES];
        let bytes = &mut storage[1..];
        let scales: [u16; 6] = [0x3800, 1, 0xbc00, 0x7bff, 0x3c00, 0x0400];
        for (i, block) in bytes.chunks_exact_mut(BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&scales[i].to_le_bytes());
            for (j, weight) in block[2..].iter_mut().enumerate() {
                *weight = (128 + i * 19 + j * 37) as u8;
            }
        }
        let mut a: [f32; WIDTH] = std::array::from_fn(|i| (i as f32 - 24.) / 17.);
        a[..4].copy_from_slice(&[1e20, 1., -1e20, -0.0]);
        let mut out = [0.; 3];
        dot_rows(bytes, &a, &mut out).unwrap();
        for (row, value) in bytes.chunks_exact(2 * BLOCK_BYTES).zip(out) {
            assert_eq!(dot(row, &a).unwrap().to_bits(), value.to_bits());
        }
        assert!(dot_rows(&bytes[..bytes.len() - 1], &a, &mut out).is_err());
        assert!(dot_rows(bytes, &a[..WIDTH - 1], &mut out).is_err());
        assert!(dot_rows(bytes, &a, &mut out[..2]).is_err());
        assert!(dot_rows(&[], &[], &mut []).is_err());
        assert!(dot_rows(&[], &a, &mut []).is_ok());
    }

    #[test]
    fn fast_rows_match_scalar_within_rounding() {
        const WIDTH: usize = BLOCK_ELEMS * 5;
        let mut bytes = vec![0_u8; 3 * 5 * BLOCK_BYTES];
        for (i, block) in bytes.chunks_exact_mut(BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&(0x3000_u16 + i as u16 * 7).to_le_bytes());
            for (j, weight) in block[2..].iter_mut().enumerate() {
                *weight = (i * 31 + j * 13) as u8;
            }
        }
        let a: Vec<f32> = (0..WIDTH).map(|i| (i as f32 - 70.) / 9.).collect();
        let mut fast = [0.; 3];
        dot_rows_fast(&bytes, &a, &mut fast).unwrap();
        for (row, value) in bytes.chunks_exact(5 * BLOCK_BYTES).zip(fast) {
            let exact = dot(row, &a).unwrap();
            assert!((exact - value).abs() <= 1e-4 * exact.abs().max(1.), "{exact} vs {value}");
        }
    }

    #[test]
    fn parallel_q8_output_preserves_rows_and_bits() {
        let pool = crate::pool::Pool::new(4);
        let width = BLOCK_ELEMS * 3;
        let rows = 257;
        let bytes = synthetic_weights(width, rows);
        let input: Vec<f32> = (0..width).map(|i| (i as f32 - 40.0) / 5.0).collect();
        let mut serial = vec![0.0; rows];
        let mut parallel = vec![0.0; rows];
        dot_rows_fast(&bytes, &input, &mut serial).unwrap();
        dot_rows_fast_parallel(&pool, &bytes, &input, &mut parallel).unwrap();
        assert!(serial.iter().zip(parallel).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(dot_rows_fast_parallel(&pool, &bytes[..bytes.len() - 1], &input, &mut serial).is_err());
    }

    fn synthetic_weights(width: usize, rows: usize) -> Vec<u8> {
        let mut bytes = vec![0; row_bytes(width).unwrap() * rows];
        for (i, block) in bytes.chunks_exact_mut(BLOCK_BYTES).enumerate() {
            block[..2].copy_from_slice(&(0x3000_u16 + (i % 119) as u16).to_le_bytes());
            for (j, weight) in block[2..].iter_mut().enumerate() {
                *weight = (i.wrapping_mul(31) + j * 13) as u8;
            }
        }
        bytes
    }

    #[test]
    #[ignore = "timing probe, run with --release --ignored --nocapture"]
    fn synthetic_q8_output_latency() {
        use std::{hint::black_box, time::Instant};

        let pool = crate::pool::Pool::new(crate::pool::Pool::default_threads());
        let (width, rows) = (2048, 248_320);
        let stride = row_bytes(width).unwrap();
        let rows_per_tile = 2 * 1024 * 1024 / stride;
        let bytes = synthetic_weights(width, rows);
        let input: Vec<f32> = (0..width).map(|i| (i % 127) as f32 * 0.03125 - 2.0).collect();
        let mut output = vec![0.0; rows];
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for trial in 0..22 {
            for offset in 0..3 {
                let mode = (trial + offset) % 3;
                let start = Instant::now();
                if mode == 2 {
                    dot_rows_fast_parallel(&pool, &bytes, &input, &mut output).unwrap();
                } else {
                    for (weights, out) in bytes
                        .chunks(rows_per_tile * stride)
                        .zip(output.chunks_mut(rows_per_tile))
                    {
                        if mode == 0 {
                            dot_rows_fast(weights, &input, out).unwrap();
                        } else {
                            dot_rows_fast_parallel(&pool, weights, &input, out).unwrap();
                        }
                    }
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                black_box(&output);
                if trial >= 2 {
                    samples[mode].push(ms);
                }
            }
        }
        for (mode, sample) in ["serial-tiles", "parallel-tiles", "parallel-resident"]
            .into_iter()
            .zip(samples.iter_mut())
        {
            sample.sort_unstable_by(f64::total_cmp);
            println!("mode={mode} threads={} p50_ms={:.3} p95_ms={:.3}",
                pool.threads(), sample[9], sample[18]);
        }
    }
}
