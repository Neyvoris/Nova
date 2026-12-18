//! Scalar math building blocks for inference.
use std::io;

fn bad() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid dimensions or non-finite math input",
    )
}

pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> io::Result<()> {
    if input.len() != out.len() {
        return Err(bad());
    }
    let inv = rms_factor(input, weight, eps)?;
    for ((y, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *y = (f64::from(x) * inv * f64::from(w)) as f32;
    }
    Ok(())
}

pub(crate) fn rms_norm_in_place(input: &mut [f32], weight: &[f32], eps: f32) -> io::Result<()> {
    let inv = rms_factor(input, weight, eps)?;
    for (x, &w) in input.iter_mut().zip(weight) {
        *x = (f64::from(*x) * inv * f64::from(w)) as f32;
    }
    Ok(())
}

fn rms_factor(input: &[f32], weight: &[f32], eps: f32) -> io::Result<f64> {
    if input.is_empty() || input.len() != weight.len() || !eps.is_finite() || eps <= 0.0 {
        return Err(bad());
    }
    let ss = input.iter().try_fold(0_f64, |sum, &x| {
        if x.is_finite() {
            Ok(sum + f64::from(x).powi(2))
        } else {
            Err(bad())
        }
    })?;
    if weight.iter().any(|w| !w.is_finite()) {
        return Err(bad());
    }
    Ok((ss / input.len() as f64 + f64::from(eps)).sqrt().recip())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> io::Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(bad());
    }
    for ((z, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *z = g * sigmoid(g) * u;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub expert: usize,
    pub weight: f32,
}

/// Selection for a softmax router. Per-layer score transforms must be
/// confirmed against the checkpoint's architecture before calling this.
pub fn route_topk(logits: &[f32], k: usize, renormalize: bool) -> io::Result<Vec<Pick>> {
    if k == 0 || k > logits.len() || logits.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let by_score = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
    if renormalize && k < order.len() {
        order.select_nth_unstable_by(k, by_score);
        order[..k].sort_unstable_by(by_score);
    } else {
        // Full softmax keeps the original addition order for the denominator.
        order.sort_unstable_by(by_score);
    }
    let max = f64::from(logits[order[0]]);
    let n = if renormalize { k } else { logits.len() };
    let mass: f64 = order[..n]
        .iter()
        .map(|&i| (f64::from(logits[i]) - max).exp())
        .sum();
    Ok(order[..k]
        .iter()
        .map(|&i| Pick {
            expert: i,
            weight: ((f64::from(logits[i]) - max).exp() / mass) as f32,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_router_ties_and_mass() {
        let a = route_topk(&[10000., 10000., 9999.], 2, true).unwrap();
        assert_eq!(
            a,
            [
                Pick {
                    expert: 0,
                    weight: 0.5
                },
                Pick {
                    expert: 1,
                    weight: 0.5
                }
            ]
        );
        let b = route_topk(&[1., 1., 1.], 1, false).unwrap();
        assert!((b[0].weight - 1. / 3.).abs() < 1e-6);
    }

    #[test]
    fn partition_preserves_topk_across_ties() {
        let logits = [0.0, -0.0, 3.0, 4.0, 3.0, 3.0, -10.0, 4.0];
        let sorted = [3, 7, 2, 4, 5, 0, 1, 6];
        for k in 1..logits.len() {
            let picks = route_topk(&logits, k, true).unwrap();
            let exp = |i| (f64::from(logits[i]) - 4.0).exp();
            let mass: f64 = sorted[..k].iter().map(|&i| exp(i)).sum();
            for (pick, &i) in picks.iter().zip(&sorted[..k]) {
                assert_eq!(pick.expert, i);
                assert_eq!(pick.weight.to_bits(), ((exp(i) / mass) as f32).to_bits());
            }
        }
    }
}
